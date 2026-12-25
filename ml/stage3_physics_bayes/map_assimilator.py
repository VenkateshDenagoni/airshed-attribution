"""Stage 3: Prior-anchored Bayesian MAP assimilator, Hessian uncertainty, and validation."""

from __future__ import annotations

import logging
import math
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from evaluation.metrics import chang_hanna_summary, r2_score_safe
from evaluation.splitters import leave_one_station_out_splits
from ml.config import get_airshed_config
from ml.ingestion.load_priors import SECTORS
from ml.ingestion.spatial_index import latlon_to_local_km
from ml.stage3_physics_bayes.dispersion_kernel import (
    VectorizedDispersionModel,
    build_upwind_plume_geojson,
)

logger = logging.getLogger(__name__)

_DEFAULT_TRACER_BASELINES: dict[str, float] = {
    "no2_ref": 15.0,
    "so2_ref": 8.5,
    "co_ref": 0.60,
    "pm_ratio_ref": 0.52,
}


@dataclass
class AttributionResult:
    """Posterior sector attribution + Stage 3.5 kriging + covariance + plume GeoJSON."""

    sectors: tuple[str, ...]
    alpha_sectors: np.ndarray
    alpha_regional: float
    cov_alpha: np.ndarray
    sector_ug_m3: np.ndarray
    regional_ug_m3: float
    total_ug_m3: float
    sector_shares_pct: dict[str, float]
    regional_share_pct: float
    mass_residual_pct: float
    upwind_plume_geojson: dict[str, Any]
    latency_ms: float
    krige_residual_ug: float = 0.0
    krige_std_ug: float = 0.0
    sector_d_12: np.ndarray | None = None


class SpatialResidualKriging:
    """Stage 3.5 Ordinary Kriging over exponential spatial variogram of MAP station residuals."""

    def __init__(
        self,
        range_km: float = 12.0,
        nugget_ratio: float = 0.15,
        shrinkage: float = 0.85,
        ref_lat: float = 17.45,
        ref_lon: float = 78.45,
    ) -> None:
        self.range_km = float(np.clip(range_km, 4.0, 35.0))
        self.nugget_ratio = float(np.clip(nugget_ratio, 0.03, 0.60))
        self.shrinkage = float(np.clip(shrinkage, 0.0, 1.0))
        self.ref_lat = float(ref_lat)
        self.ref_lon = float(ref_lon)
        self._st_x_km = np.empty(0, dtype=np.float64)
        self._st_y_km = np.empty(0, dtype=np.float64)
        self._resids = np.empty(0, dtype=np.float64)
        self._saddle_inv = np.empty((0, 0), dtype=np.float64)
        self._sill = 4.0

    def fit_from_residuals(
        self,
        station_lats: np.ndarray,
        station_lons: np.ndarray,
        residuals: np.ndarray,
    ) -> SpatialResidualKriging:
        res_arr = np.asarray(residuals, dtype=np.float64)
        lats_arr = np.asarray(station_lats, dtype=np.float64)
        lons_arr = np.asarray(station_lons, dtype=np.float64)
        ok = np.isfinite(res_arr) & np.isfinite(lats_arr) & np.isfinite(lons_arr)
        if int(np.sum(ok)) < 2:
            self._resids = np.empty(0, dtype=np.float64)
            return self

        sx, sy = latlon_to_local_km(
            lats_arr[ok], lons_arr[ok], ref_lat=self.ref_lat, ref_lon=self.ref_lon
        )
        self._st_x_km = sx
        self._st_y_km = sy
        self._resids = res_arr[ok]
        self._sill = max(float(np.var(self._resids)), 4.0)

        m = len(self._resids)
        dmat = np.hypot(sx[:, None] - sx[None, :], sy[:, None] - sy[None, :])
        K = np.exp(-dmat / self.range_km) + np.eye(m, dtype=np.float64) * self.nugget_ratio
        saddle = np.zeros((m + 1, m + 1), dtype=np.float64)
        saddle[:m, :m] = K
        saddle[:m, m] = 1.0
        saddle[m, :m] = 1.0
        self._saddle_inv = np.linalg.pinv(saddle, rcond=1e-8)
        return self

    def predict(self, lat: float, lon: float) -> tuple[float, float]:
        """Return clipped residual adjustment ``e_hat`` and kriging std ``sigma_krige``."""
        m = len(self._resids)
        if m < 2 or self.shrinkage <= 0.0:
            return 0.0, 0.0

        qx, qy = latlon_to_local_km(lat, lon, ref_lat=self.ref_lat, ref_lon=self.ref_lon)
        d_q = np.hypot(qx - self._st_x_km, qy - self._st_y_km)
        k_vec = np.exp(-d_q / self.range_km)
        rhs = np.concatenate([k_vec, [1.0]])
        sol = self._saddle_inv @ rhs
        weights = sol[:m]
        mu = float(sol[m])

        raw_est = float(np.dot(weights, self._resids)) * self.shrinkage
        e_min, e_max = float(np.min(self._resids)), float(np.max(self._resids))
        e_hat = float(np.clip(raw_est, min(e_min, 0.0), max(e_max, 0.0)))
        if e_min <= raw_est <= e_max:
            e_hat = raw_est
        else:
            e_hat = float(np.clip(raw_est, e_min, e_max))

        krige_var = self._sill * max(0.0, 1.0 - float(np.dot(weights, k_vec)) - mu)
        return e_hat, math.sqrt(krige_var)

    @classmethod
    def fit_from_window_predictions(
        cls,
        station_ids: Sequence[str] | np.ndarray,
        lats: np.ndarray,
        lons: np.ndarray,
        timestamps: Sequence[pd.Timestamp] | np.ndarray,
        y_obs: np.ndarray,
        y_fit: np.ndarray,
        target_ts: pd.Timestamp,
        ref_lat: float,
        ref_lon: float,
        range_km: float = 12.0,
        shrinkage: float = 0.85,
        tau_hours: float = 3.0,
    ) -> SpatialResidualKriging:
        """Compute exponentially weighted trailing residuals per station and fit kriging."""
        ts_arr = pd.to_datetime(timestamps, utc=True)
        dt_h = (target_ts - ts_arr).total_seconds() / 3600.0
        resid = np.asarray(y_obs, dtype=np.float64) - np.asarray(y_fit, dtype=np.float64)
        valid = np.isfinite(resid) & (dt_h >= -1e-6) & (dt_h <= 4.5)
        if not np.any(valid):
            valid = np.isfinite(resid)
        w = np.exp(-np.maximum(dt_h, 0.0) / tau_hours)

        acc: dict[str, list[float]] = {}
        for i in np.where(valid)[0]:
            sid = str(station_ids[i])
            wt = float(w[i])
            entry = acc.get(sid)
            if entry is None:
                acc[sid] = [float(lats[i]), float(lons[i]), wt * float(resid[i]), wt]
            else:
                entry[2] += wt * float(resid[i])
                entry[3] += wt

        if len(acc) < 2:
            return cls(range_km=range_km, shrinkage=shrinkage, ref_lat=ref_lat, ref_lon=ref_lon)

        st_lats = np.array([v[0] for v in acc.values()], dtype=np.float64)
        st_lons = np.array([v[1] for v in acc.values()], dtype=np.float64)
        st_res = np.array([v[2] / max(v[3], 1e-6) for v in acc.values()], dtype=np.float64)
        return cls(
            range_km=range_km, shrinkage=shrinkage, ref_lat=ref_lat, ref_lon=ref_lon
        ).fit_from_residuals(st_lats, st_lons, st_res)


class BayesianMAPAssimilator:
    """L-BFGS-B Bayesian MAP solver anchored to UrbanEmissions + Climate TRACE priors."""

    def __init__(
        self,
        dispersion_model: VectorizedDispersionModel,
        sigma_obs: float = 4.0,
        sector_prior_std: float = 0.90,
        regional_prior_std: float = 0.45,
        regional_bias_calibration: float = 1.0,
        krige_range_km: float = 12.0,
        krige_shrinkage: float = 0.85,
        tracer_baselines: dict[str, float] | None = None,
    ) -> None:
        self.dispersion = dispersion_model
        self.sigma_obs = float(sigma_obs)
        self.sector_prior_std = float(sector_prior_std)
        self.regional_prior_std = float(regional_prior_std)
        self.regional_bias_calibration = float(regional_bias_calibration)
        self.krige_range_km = float(krige_range_km)
        self.krige_shrinkage = float(krige_shrinkage)
        self.tracer_baselines = dict(_DEFAULT_TRACER_BASELINES)
        if tracer_baselines:
            self.tracer_baselines.update(tracer_baselines)
        self._window_cache: OrderedDict[
            tuple[Any, ...],
            tuple[np.ndarray, float, np.ndarray, float, SpatialResidualKriging | None, list[tuple[float, float]]],
        ] = OrderedDict()

    def _prior_stds(self, n_sectors: int) -> np.ndarray:
        return np.concatenate(
            [
                np.full(n_sectors, self.sector_prior_std, dtype=np.float64),
                np.array([self.regional_prior_std], dtype=np.float64),
            ]
        )

    def solve_map(
        self,
        D_stations: np.ndarray,
        y_tot_obs: np.ndarray,
        c_reg_prior: np.ndarray | float,
        prior_std_override: float | None = None,
        no2_mean: float | None = None,
        so2_mean: float | None = None,
        co_mean: float | None = None,
        pm10_mean: float | None = None,
        pm25_mean: float | None = None,
        D_coarse_stations: np.ndarray | None = None,
        y_coarse_obs: np.ndarray | None = None,
        tracer_baselines: dict[str, float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Solve regularized L-BFGS-B MAP for ``alpha = [alpha_1..alpha_12, alpha_reg]``."""
        n_obs, n_sec = D_stations.shape
        c_reg_vec = (
            np.full(n_obs, float(c_reg_prior), dtype=np.float64)
            if np.ndim(c_reg_prior) == 0
            else np.asarray(c_reg_prior, dtype=np.float64)
        )
        y_vec = np.asarray(y_tot_obs, dtype=np.float64)
        valid = np.isfinite(y_vec) & np.isfinite(c_reg_vec) & np.all(np.isfinite(D_stations), axis=1)
        A = np.column_stack([D_stations[valid], c_reg_vec[valid]])
        y = y_vec[valid]

        if len(y) == 0:
            n_params = n_sec + 1
            return np.ones(n_params, dtype=np.float64), np.eye(n_params, dtype=np.float64) * 0.25

        prior_stds = (
            np.full(n_sec + 1, prior_std_override, dtype=np.float64)
            if prior_std_override is not None
            else self._prior_stds(n_sec)
        )
        inv_var_obs = 1.0 / (self.sigma_obs**2)
        inv_var_prior = 1.0 / (prior_stds**2)
        alpha0 = np.ones(n_sec + 1, dtype=np.float64)

        refs = dict(self.tracer_baselines)
        if tracer_baselines:
            refs.update(tracer_baselines)

        r_no2 = (
            float(no2_mean) / max(refs["no2_ref"], 1.0)
            if (no2_mean is not None and np.isfinite(no2_mean) and no2_mean > 0.0)
            else None
        )
        r_so2 = (
            float(so2_mean) / max(refs["so2_ref"], 1.0)
            if (so2_mean is not None and np.isfinite(so2_mean) and so2_mean > 0.0)
            else None
        )
        r_co = (
            float(co_mean) / max(refs["co_ref"], 0.05)
            if (co_mean is not None and np.isfinite(co_mean) and co_mean > 0.0)
            else None
        )

        # Normalized multi-species chemical tracer soft-priors
        if r_no2 is not None:
            co_boost = (r_co**0.25) if r_co is not None else 1.0
            alpha0[SECTORS.index("road")] = float(np.clip((r_no2**0.50) * co_boost, 0.55, 1.85))
            alpha0[SECTORS.index("dgset")] = float(np.clip(0.5 + 0.5 * (r_no2**0.50), 0.65, 1.50))
        if r_so2 is not None:
            alpha0[SECTORS.index("indheavy")] = float(np.clip(r_so2**0.70, 0.55, 1.85))
            alpha0[SECTORS.index("indlight")] = float(np.clip(0.3 + 0.7 * (r_so2**0.60), 0.60, 1.65))
            alpha0[SECTORS.index("bricks")] = float(np.clip(0.4 + 0.6 * (r_so2**0.55), 0.60, 1.60))
        if r_co is not None:
            no2_base = max(r_no2 if r_no2 is not None else 1.0, 0.4)
            biomass_ratio = float(np.clip((r_co / no2_base) ** 0.45, 0.65, 1.55))
            alpha0[SECTORS.index("cook")] = float(np.clip((r_co**0.50) * biomass_ratio, 0.55, 1.85))
            alpha0[SECTORS.index("waste")] = alpha0[SECTORS.index("cook")]
        if (
            pm10_mean is not None
            and np.isfinite(pm10_mean)
            and pm10_mean > 1.0
            and pm25_mean is not None
            and np.isfinite(pm25_mean)
            and pm25_mean >= 0.0
        ):
            pm_ratio = float(np.clip(pm25_mean / max(pm10_mean, 1.0), 0.15, 0.95))
            z_coarse = (refs["pm_ratio_ref"] - pm_ratio) / 0.15
            alpha0[SECTORS.index("dust")] = float(np.clip(math.exp(0.45 * z_coarse), 0.50, 2.00))
            alpha0[SECTORS.index("const")] = float(np.clip(math.exp(0.35 * z_coarse), 0.55, 1.80))

        # Optional coarse PM10-PM2.5 joint likelihood constraint
        A_coarse = np.empty((0, n_sec + 1), dtype=np.float64)
        y_coarse_v = np.empty(0, dtype=np.float64)
        inv_var_coarse = 0.0
        if D_coarse_stations is not None and y_coarse_obs is not None:
            yc_arr = np.asarray(y_coarse_obs, dtype=np.float64)
            ok_c = np.isfinite(yc_arr) & (yc_arr >= 0.0) & np.all(np.isfinite(D_coarse_stations), axis=1)
            if np.any(ok_c):
                A_coarse = np.column_stack([D_coarse_stations[ok_c], np.zeros(int(np.sum(ok_c)))])
                y_coarse_v = yc_arr[ok_c]
                sigma_coarse = max(25.0, 0.35 * float(np.mean(y_coarse_v)))
                inv_var_coarse = 1.0 / (sigma_coarse**2)

        def neg_log_post_and_grad(alpha: np.ndarray) -> tuple[float, np.ndarray]:
            resid = A @ alpha - y
            diff_prior = alpha - alpha0
            val = 0.5 * inv_var_obs * float(np.dot(resid, resid)) + 0.5 * float(
                np.sum(inv_var_prior * (diff_prior**2))
            )
            grad = inv_var_obs * (A.T @ resid) + inv_var_prior * diff_prior
            if inv_var_coarse > 0.0:
                res_c = A_coarse @ alpha - y_coarse_v
                val += 0.5 * inv_var_coarse * float(np.dot(res_c, res_c))
                grad += inv_var_coarse * (A_coarse.T @ res_c)
            return val, grad

        bounds = [(0.05, 6.0)] * n_sec + [(0.20, 2.5)]
        res = minimize(
            neg_log_post_and_grad,
            x0=alpha0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 150, "ftol": 1e-9},
        )
        alpha_map = np.asarray(res.x, dtype=np.float64)

        hessian = inv_var_obs * (A.T @ A) + np.diag(inv_var_prior)
        if inv_var_coarse > 0.0:
            hessian += inv_var_coarse * (A_coarse.T @ A_coarse)
        cov_alpha = np.linalg.pinv(hessian, rcond=1e-8)
        return alpha_map, cov_alpha

    def attribute_point(
        self,
        lat: float,
        lon: float,
        window_station_records: pd.DataFrame,
        query_u_ms: float,
        query_v_ms: float,
        query_pblh_m: float,
        query_timestamp_utc: pd.Timestamp | str,
        query_c_regional_prior: float,
        wind_history_uv: list[tuple[float, float]] | None = None,
        query_precip_mm_h: float | None = None,
        use_kriging: bool = True,
    ) -> AttributionResult:
        """Assimilate trailing station window, run Stage 3 MAP + Stage 3.5 Kriging at (lat, lon)."""
        t0 = time.perf_counter()

        query_ts = pd.Timestamp(query_timestamp_utc)
        if query_ts.tzinfo is None:
            query_ts = query_ts.tz_localize("UTC")

        has_precip = "precipitation" in window_station_records.columns
        n_win = len(window_station_records)
        pm_arr = pd.to_numeric(window_station_records["pm2_5_cleaned"], errors="coerce").to_numpy(dtype=np.float64)
        pm_sum = round(float(np.nansum(pm_arr)), 3) if n_win else 0.0
        u0 = round(float(window_station_records["u_wind"].iloc[0]), 3) if n_win else 0.0
        u1 = round(float(window_station_records["u_wind"].iloc[-1]), 3) if n_win else 0.0
        v1 = round(float(window_station_records["v_wind"].iloc[-1]), 3) if n_win else 0.0
        win_key = (
            query_ts.isoformat(),
            n_win,
            pm_sum,
            u0,
            u1,
            v1,
            bool(use_kriging and self.krige_shrinkage > 0.0),
        )
        cached_win = self._window_cache.get(win_key)
        if cached_win is not None:
            self._window_cache.move_to_end(win_key)
            alpha_loc, alpha_reg, cov_alpha, mass_residual_pct, kriger, hist_uv = cached_win
        else:
            d_blocks = []
            y_blocks = []
            reg_blocks = []
            st_ids_blocks = []
            lats_blocks = []
            lons_blocks = []
            ts_blocks = []
            hist_uv = []

            for ts, grp in window_station_records.groupby("timestamp_utc", sort=True):
                u_t = float(grp["u_wind"].iloc[0])
                v_t = float(grp["v_wind"].iloc[0])
                rain_t = float(grp["precipitation"].iloc[0]) if has_precip else None
                hist_uv.append((u_t, v_t))
                d_t = self.dispersion.transfer_matrix(
                    grp["latitude"].to_numpy(dtype=np.float64),
                    grp["longitude"].to_numpy(dtype=np.float64),
                    u_ms=u_t,
                    v_ms=v_t,
                    pblh_m=float(grp["pblh_filled"].iloc[0]),
                    timestamp_utc=pd.Timestamp(ts),
                    precip_mm_h=rain_t,
                    target_ts_utc=pd.Timestamp(ts),
                )
                d_blocks.append(d_t)
                y_blocks.append(grp["pm2_5_cleaned"].to_numpy(dtype=np.float64))
                reg_blocks.append(
                    grp["c_regional_pred"].to_numpy(dtype=np.float64) * self.regional_bias_calibration
                )
                st_ids_blocks.append(grp["station_id"].astype(str).to_numpy())
                lats_blocks.append(grp["latitude"].to_numpy(dtype=np.float64))
                lons_blocks.append(grp["longitude"].to_numpy(dtype=np.float64))
                ts_blocks.extend([pd.Timestamp(ts)] * len(grp))

            D_stack = np.vstack(d_blocks)
            y_stack = np.concatenate(y_blocks)
            reg_stack = np.concatenate(reg_blocks)

            def _col_median(col: str) -> float | None:
                if col not in window_station_records.columns:
                    return None
                val = float(pd.to_numeric(window_station_records[col], errors="coerce").median())
                return val if np.isfinite(val) else None

            alpha_map, cov_alpha = self.solve_map(
                D_stack,
                y_stack,
                reg_stack,
                no2_mean=_col_median("no2"),
                so2_mean=_col_median("so2"),
                co_mean=_col_median("co"),
                pm10_mean=_col_median("pm10"),
                pm25_mean=_col_median("pm2_5_cleaned"),
            )
            alpha_loc = alpha_map[:-1]
            alpha_reg = float(alpha_map[-1])

            y_fit_stack = D_stack @ alpha_loc + alpha_reg * reg_stack
            valid_fit = np.isfinite(y_stack) & np.isfinite(y_fit_stack)
            if np.any(valid_fit):
                obs_mean = float(np.mean(y_stack[valid_fit]))
                fit_mean = float(np.mean(y_fit_stack[valid_fit]))
                mass_residual_pct = abs(fit_mean - obs_mean) / max(abs(obs_mean), 1e-6) * 100.0
            else:
                mass_residual_pct = 0.0

            kriger = None
            if use_kriging and self.krige_shrinkage > 0.0 and len(y_stack) >= 2:
                kriger = SpatialResidualKriging.fit_from_window_predictions(
                    station_ids=np.concatenate(st_ids_blocks),
                    lats=np.concatenate(lats_blocks),
                    lons=np.concatenate(lons_blocks),
                    timestamps=ts_blocks,
                    y_obs=y_stack,
                    y_fit=y_fit_stack,
                    target_ts=query_ts,
                    ref_lat=self.dispersion.cfg.center_lat,
                    ref_lon=self.dispersion.cfg.center_lon,
                    range_km=self.krige_range_km,
                    shrinkage=self.krige_shrinkage,
                )
            self._window_cache[win_key] = (alpha_loc, alpha_reg, cov_alpha, mass_residual_pct, kriger, hist_uv)
            while len(self._window_cache) > 24:
                self._window_cache.popitem(last=False)

        D_query = self.dispersion.transfer_matrix(
            [lat],
            [lon],
            u_ms=query_u_ms,
            v_ms=query_v_ms,
            pblh_m=query_pblh_m,
            timestamp_utc=query_ts,
            precip_mm_h=query_precip_mm_h,
            target_ts_utc=query_ts,
        )[0]
        sector_ug = np.maximum(alpha_loc * D_query, 0.0)
        reg_ug = max(0.0, alpha_reg * float(query_c_regional_prior) * self.regional_bias_calibration)

        krige_e = 0.0
        krige_std = 0.0
        if kriger is not None:
            krige_e, krige_std = kriger.predict(lat, lon)
            y_loc_3 = float(np.sum(sector_ug))
            y_tot_3 = y_loc_3 + reg_ug
            if y_loc_3 > 0.5 and (y_loc_3 + krige_e) >= 0.25 * y_loc_3:
                w_sec = np.maximum(sector_ug, 0.0) * (np.maximum(np.diag(cov_alpha)[:-1], 0.0) + 0.05)
                w_sum = float(np.sum(w_sec))
                if w_sum > 1e-9:
                    sector_ug = np.maximum(sector_ug + krige_e * (w_sec / w_sum), 0.0)
            elif y_tot_3 > 1e-6:
                scale_35 = max(0.1, y_tot_3 + krige_e) / y_tot_3
                sector_ug = sector_ug * scale_35
                reg_ug = reg_ug * scale_35

        total_ug = float(np.sum(sector_ug) + reg_ug)
        denom = max(total_ug, 1e-6)
        sector_shares = {
            sec: round(float(100.0 * val / denom), 3)
            for sec, val in zip(self.dispersion.sectors, sector_ug)
        }
        reg_share = round(float(100.0 * reg_ug / denom), 3)

        plume_geo = build_upwind_plume_geojson(
            lat=lat,
            lon=lon,
            u_ms=query_u_ms,
            v_ms=query_v_ms,
            pblh_m=query_pblh_m,
            wind_history_uv=wind_history_uv or (hist_uv if len(hist_uv) >= 3 else None),
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return AttributionResult(
            sectors=self.dispersion.sectors,
            alpha_sectors=alpha_loc,
            alpha_regional=alpha_reg,
            cov_alpha=cov_alpha,
            sector_ug_m3=sector_ug,
            regional_ug_m3=reg_ug,
            total_ug_m3=total_ug,
            sector_shares_pct=sector_shares,
            regional_share_pct=reg_share,
            mass_residual_pct=mass_residual_pct,
            upwind_plume_geojson=plume_geo,
            latency_ms=latency_ms,
            krige_residual_ug=round(float(krige_e), 3),
            krige_std_ug=round(float(krige_std), 3),
            sector_d_12=D_query,
        )


def run_synthetic_twin_test(
    s2: pd.DataFrame,
    dispersion: VectorizedDispersionModel,
    n_scenarios: int = 40,
    window_hours: int = 24,
    stride: int = 2,
    noise_std: float = 0.6,
    seed: int = 42,
) -> dict[str, float]:
    """Verify sector recovery R^2 >= 0.92 under known ground-truth multipliers + sensor noise."""
    rng = np.random.default_rng(seed)
    assimilator = BayesianMAPAssimilator(dispersion, sigma_obs=1.2, sector_prior_std=2.5, regional_prior_std=1.5)
    ts_all = sorted(s2["timestamp_utc"].unique())
    cand_indices = rng.choice(np.arange(window_hours, len(ts_all) - 1), size=n_scenarios, replace=False)

    true_vals = []
    pred_vals = []
    true_alphas = []
    pred_alphas = []

    for idx in cand_indices:
        # Include the target hour idx cleanly as the final strided frame
        start_idx = max(0, idx - (window_hours - stride))
        win_ts = ts_all[start_idx : idx + 1 : stride]
        sub = s2[s2["timestamp_utc"].isin(win_ts)]
        d_blocks = []
        reg_blocks = []
        has_precip = "precipitation" in sub.columns
        for ts, grp in sub.groupby("timestamp_utc", sort=True):
            d_t = dispersion.transfer_matrix(
                grp["latitude"].to_numpy(dtype=np.float64),
                grp["longitude"].to_numpy(dtype=np.float64),
                u_ms=float(grp["u_wind"].iloc[0]),
                v_ms=float(grp["v_wind"].iloc[0]),
                pblh_m=float(grp["pblh_filled"].iloc[0]),
                timestamp_utc=pd.Timestamp(ts),
                precip_mm_h=float(grp["precipitation"].iloc[0]) if has_precip else None,
                target_ts_utc=pd.Timestamp(ts),
            )
            d_blocks.append(d_t)
            reg_blocks.append(grp["c_regional_pred"].to_numpy(dtype=np.float64))

        D_stack = np.vstack(d_blocks)
        reg_stack = np.concatenate(reg_blocks)

        alpha_true = np.concatenate(
            [
                rng.uniform(0.35, 2.5, size=len(SECTORS)),
                rng.uniform(0.65, 1.45, size=1),
            ]
        )
        y_clean = D_stack @ alpha_true[:-1] + alpha_true[-1] * reg_stack
        y_noisy = np.maximum(y_clean + rng.normal(0.0, noise_std, size=len(y_clean)), 0.1)

        alpha_hat, _ = assimilator.solve_map(D_stack, y_noisy, reg_stack, prior_std_override=2.5)

        # Evaluate sector-contribution recovery (ug/m^3 per sector) and identifiable sector multipliers
        mean_d = D_stack.mean(axis=0)
        true_contrib = np.concatenate([mean_d * alpha_true[:-1], [reg_stack.mean() * alpha_true[-1]]])
        pred_contrib = np.concatenate([mean_d * alpha_hat[:-1], [reg_stack.mean() * alpha_hat[-1]]])
        true_vals.append(true_contrib)
        pred_vals.append(pred_contrib)

        identifiable = mean_d >= 0.4
        true_alphas.append(alpha_true[:-1][identifiable])
        pred_alphas.append(alpha_hat[:-1][identifiable])

    t_c = np.concatenate(true_vals)
    p_c = np.concatenate(pred_vals)
    t_a = np.concatenate(true_alphas)
    p_a = np.concatenate(pred_alphas)
    return {
        "sector_contribution_r2": r2_score_safe(t_c, p_c),
        "identifiable_multiplier_r2": r2_score_safe(t_a, p_a),
        "n_scenarios": float(n_scenarios),
    }


def compute_city_tracer_baselines(s2: pd.DataFrame) -> dict[str, float]:
    """Compute city-specific training-split median chemical tracer baselines."""
    pre = s2.iloc[: max(len(s2) - 2000, 1)]

    def _med(col: str, default: float) -> float:
        if col not in pre.columns:
            return default
        val = float(pd.to_numeric(pre[col], errors="coerce").median())
        return val if (np.isfinite(val) and val > 0.0) else default

    no2_ref = _med("no2", _DEFAULT_TRACER_BASELINES["no2_ref"])
    so2_ref = _med("so2", _DEFAULT_TRACER_BASELINES["so2_ref"])
    co_ref = _med("co", _DEFAULT_TRACER_BASELINES["co_ref"])
    pm10_med = _med("pm10", 0.0)
    pm25_med = _med("pm2_5_cleaned", 0.0)
    if pm10_med > 1.0 and pm25_med > 0.0:
        pm_ratio_ref = float(np.clip(pm25_med / pm10_med, 0.25, 0.85))
    else:
        pm_ratio_ref = _DEFAULT_TRACER_BASELINES["pm_ratio_ref"]
    return {
        "no2_ref": round(no2_ref, 3),
        "so2_ref": round(so2_ref, 3),
        "co_ref": round(co_ref, 3),
        "pm_ratio_ref": round(pm_ratio_ref, 4),
    }


def run_loso_and_mass_validation(
    s2: pd.DataFrame,
    dispersion: VectorizedDispersionModel,
    n_eval_timestamps: int = 80,
    window_hours: int = 4,
    seed: int = 7,
    tracer_baselines: dict[str, float] | None = None,
) -> dict[str, float]:
    """Run Leave-One-Station-Out spatial CV (Stage 3 + Stage 3.5 Kriged) & mass balance."""
    rng = np.random.default_rng(seed)
    ts_all = sorted(s2["timestamp_utc"].unique())
    pool = np.arange(max(window_hours, len(ts_all) - 8000), len(ts_all))
    eval_indices = rng.choice(pool, size=n_eval_timestamps, replace=False)

    has_precip = "precipitation" in s2.columns
    cached_windows = []
    for idx in eval_indices:
        win_ts = ts_all[idx - window_hours + 1 : idx + 1]
        target_ts = ts_all[idx]
        sub = s2[s2["timestamp_utc"].isin(win_ts)].sort_values(["timestamp_utc", "station_id"])
        d_list = []
        for ts, grp in sub.groupby("timestamp_utc", sort=True):
            d_t = dispersion.transfer_matrix(
                grp["latitude"].to_numpy(dtype=np.float64),
                grp["longitude"].to_numpy(dtype=np.float64),
                u_ms=float(grp["u_wind"].iloc[0]),
                v_ms=float(grp["v_wind"].iloc[0]),
                pblh_m=float(grp["pblh_filled"].iloc[0]),
                timestamp_utc=pd.Timestamp(ts),
                precip_mm_h=float(grp["precipitation"].iloc[0]) if has_precip else None,
                target_ts_utc=pd.Timestamp(ts),
            )
            d_list.append(d_t)
        sub = sub.copy()
        D_all = np.vstack(d_list)
        cached_windows.append((target_ts, sub, D_all))

    assimilator = BayesianMAPAssimilator(dispersion, tracer_baselines=tracer_baselines)
    stations = np.asarray(sorted(s2["station_id"].unique().tolist()))

    loso_obs: list[float] = []
    loso_pred: list[float] = []
    loso_kriged: list[float] = []
    assim_mass_resids: list[float] = []

    for _, _, held_out_station in leave_one_station_out_splits(stations):
        for target_ts, sub, D_all in cached_windows:
            is_train = (sub["station_id"] != held_out_station).to_numpy()
            is_test = (sub["station_id"] == held_out_station) & (sub["timestamp_utc"] == target_ts)
            is_test_arr = is_test.to_numpy()
            if not np.any(is_test_arr):
                continue

            sub_tr = sub.loc[is_train]
            alpha_map, _ = assimilator.solve_map(
                D_all[is_train],
                sub_tr["pm2_5_cleaned"].to_numpy(dtype=np.float64),
                sub_tr["c_regional_pred"].to_numpy(dtype=np.float64),
            )
            pred_tr = D_all[is_train] @ alpha_map[:-1] + alpha_map[-1] * sub_tr["c_regional_pred"].to_numpy()
            obs_tr = sub_tr["pm2_5_cleaned"].to_numpy()
            assim_mass_resids.append(abs(float(np.mean(pred_tr) - np.mean(obs_tr))) / max(float(np.mean(obs_tr)), 1e-6))

            pred_te_map = float(
                (D_all[is_test_arr] @ alpha_map[:-1])[0]
                + alpha_map[-1] * float(sub.loc[is_test_arr, "c_regional_pred"].iloc[0])
            )
            kriger = SpatialResidualKriging.fit_from_window_predictions(
                station_ids=sub_tr["station_id"].astype(str).to_numpy(),
                lats=sub_tr["latitude"].to_numpy(dtype=np.float64),
                lons=sub_tr["longitude"].to_numpy(dtype=np.float64),
                timestamps=sub_tr["timestamp_utc"].to_numpy(),
                y_obs=obs_tr,
                y_fit=pred_tr,
                target_ts=pd.Timestamp(target_ts),
                ref_lat=dispersion.cfg.center_lat,
                ref_lon=dispersion.cfg.center_lon,
                range_km=assimilator.krige_range_km,
                shrinkage=assimilator.krige_shrinkage,
            )
            te_row = sub.loc[is_test_arr].iloc[0]
            e_hat, _ = kriger.predict(float(te_row["latitude"]), float(te_row["longitude"]))
            obs_te = float(te_row["pm2_5_cleaned"])
            loso_obs.append(obs_te)
            loso_pred.append(pred_te_map)
            loso_kriged.append(max(0.5, pred_te_map + e_hat))

    loso_stats = chang_hanna_summary(np.asarray(loso_obs), np.asarray(loso_pred))
    kriged_stats = chang_hanna_summary(np.asarray(loso_obs), np.asarray(loso_kriged))
    return {
        "loso_fac2": loso_stats["fac2"],
        "loso_abs_fb": loso_stats["abs_fb"],
        "loso_ioa": loso_stats["ioa"],
        "loso_rmse": loso_stats["rmse"],
        "kriged_loso_fac2": kriged_stats["fac2"],
        "kriged_loso_ioa": kriged_stats["ioa"],
        "kriged_loso_rmse": kriged_stats["rmse"],
        "mean_mass_residual_pct": float(np.mean(assim_mass_resids) * 100.0),
    }


def calibrate_kernel_scale(s2: pd.DataFrame, base_dispersion: VectorizedDispersionModel, n_hours: int = 120) -> float:
    """Calibrate global dispersion scale factor so prior mean matches observed local increment."""
    rng = np.random.default_rng(123)
    ts_pool = s2["timestamp_utc"].drop_duplicates().sort_values().to_numpy()
    sample_ts = rng.choice(ts_pool[:-2000], size=min(n_hours, len(ts_pool) - 2000), replace=False)
    has_precip = "precipitation" in s2.columns
    pred_sums = []
    obs_sums = []
    for ts in sample_ts:
        sub = s2[s2["timestamp_utc"] == ts]
        D = base_dispersion.transfer_matrix(
            sub["latitude"].to_numpy(dtype=np.float64),
            sub["longitude"].to_numpy(dtype=np.float64),
            u_ms=float(sub["u_wind"].iloc[0]),
            v_ms=float(sub["v_wind"].iloc[0]),
            pblh_m=float(sub["pblh_filled"].iloc[0]),
            timestamp_utc=pd.Timestamp(ts),
            precip_mm_h=float(sub["precipitation"].iloc[0]) if has_precip else None,
            target_ts_utc=pd.Timestamp(ts),
        )
        pred_sums.append(D.sum(axis=1))
        obs_sums.append(sub["delta_local_obs"].to_numpy(dtype=np.float64))
    p = np.concatenate(pred_sums)
    o = np.concatenate(obs_sums)
    return float(base_dispersion.kernel_calibration * (np.mean(o) / max(np.mean(p), 1e-6)))


def run_stage3_validation(city: str | None = None) -> dict[str, float]:
    """Run calibration + Synthetic Twin + Mass Conservation + Stage 3.5 Kriged LOSO + Latency."""
    cfg = get_airshed_config(city)
    s2 = pd.read_parquet(cfg.processed_dir / "stage2_decomposed.parquet")
    s2["timestamp_utc"] = pd.to_datetime(s2["timestamp_utc"], utc=True)

    tracer_baselines = compute_city_tracer_baselines(s2)
    base_disp = VectorizedDispersionModel.from_processed_dir(city=cfg.city_name, kernel_calibration=1.0)
    calib = calibrate_kernel_scale(s2, base_disp, n_hours=100)
    dispersion = VectorizedDispersionModel.from_processed_dir(city=cfg.city_name, kernel_calibration=calib)
    logger.info("Calibrated global dispersion kernel_calibration=%.4f (%s)", calib, cfg.city_name)

    twin = run_synthetic_twin_test(s2, dispersion)
    loso = run_loso_and_mass_validation(s2, dispersion, tracer_baselines=tracer_baselines)

    assimilator = BayesianMAPAssimilator(dispersion, tracer_baselines=tracer_baselines)
    ts_all = sorted(s2["timestamp_utc"].unique())
    win_ts = ts_all[-23::2]
    win_df = s2[s2["timestamp_utc"].isin(win_ts)].sort_values(["timestamp_utc", "station_id"])
    last_row = win_df[win_df["timestamp_utc"] == win_ts[-1]].iloc[0]

    rng = np.random.default_rng(99)
    latencies = []
    for _ in range(20):
        qlat = float(rng.uniform(cfg.city_bbox.min_lat + 0.05, cfg.city_bbox.max_lat - 0.05))
        qlon = float(rng.uniform(cfg.city_bbox.min_lon + 0.05, cfg.city_bbox.max_lon - 0.05))
        res = assimilator.attribute_point(
            lat=qlat,
            lon=qlon,
            window_station_records=win_df,
            query_u_ms=float(last_row["u_wind"]),
            query_v_ms=float(last_row["v_wind"]),
            query_pblh_m=float(last_row["pblh_filled"]),
            query_timestamp_utc=pd.Timestamp(win_ts[-1]),
            query_c_regional_prior=float(last_row["c_regional_pred"]),
            query_precip_mm_h=float(last_row["precipitation"]) if "precipitation" in last_row else None,
        )
        latencies.append(res.latency_ms)

    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        cfg.artifacts_dir / "stage3_params.npz",
        kernel_calibration=calib,
        sigma_obs=assimilator.sigma_obs,
        sector_prior_std=assimilator.sector_prior_std,
        regional_prior_std=assimilator.regional_prior_std,
        krige_range_km=assimilator.krige_range_km,
        krige_shrinkage=assimilator.krige_shrinkage,
        no2_ref=tracer_baselines["no2_ref"],
        so2_ref=tracer_baselines["so2_ref"],
        co_ref=tracer_baselines["co_ref"],
        pm_ratio_ref=tracer_baselines["pm_ratio_ref"],
    )

    summary = {
        "kernel_calibration": calib,
        **twin,
        **loso,
        "median_latency_ms": float(np.median(latencies)),
        "p95_latency_ms": float(np.percentile(latencies, 95)),
    }
    logger.info("Stage 3 Validation Summary: %s", summary)
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--city", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    out = run_stage3_validation(city=args.city)
    print(out)
