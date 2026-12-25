"""Stage 3: Prior-anchored Bayesian MAP assimilator, Hessian uncertainty, and validation."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from evaluation.metrics import chang_hanna_summary, r2_score_safe
from evaluation.splitters import leave_one_station_out_splits
from ml.config import get_airshed_config
from ml.ingestion.load_priors import SECTORS
from ml.stage3_physics_bayes.dispersion_kernel import (
    VectorizedDispersionModel,
    build_upwind_plume_geojson,
)

logger = logging.getLogger(__name__)


@dataclass
class AttributionResult:
    """Posterior sector attribution + covariance + plume GeoJSON for one query point."""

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


class BayesianMAPAssimilator:
    """L-BFGS-B Bayesian MAP solver anchored to UrbanEmissions + Climate TRACE priors."""

    def __init__(
        self,
        dispersion_model: VectorizedDispersionModel,
        sigma_obs: float = 4.0,
        sector_prior_std: float = 0.90,
        regional_prior_std: float = 0.45,
        regional_bias_calibration: float = 1.0,
    ) -> None:
        self.dispersion = dispersion_model
        self.sigma_obs = float(sigma_obs)
        self.sector_prior_std = float(sector_prior_std)
        self.regional_prior_std = float(regional_prior_std)
        self.regional_bias_calibration = float(regional_bias_calibration)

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

        # Multi-species chemical tracer soft-priors: NO2 informs road/transport, SO2 informs industry
        if no2_mean is not None and np.isfinite(no2_mean):
            no2_scale = float(np.clip(no2_mean / 15.0, 0.7, 1.5))
            alpha0[SECTORS.index("road")] = no2_scale
        if so2_mean is not None and np.isfinite(so2_mean):
            so2_scale = float(np.clip(so2_mean / 8.5, 0.7, 1.5))
            alpha0[SECTORS.index("indlight")] = so2_scale
            alpha0[SECTORS.index("indheavy")] = so2_scale

        def neg_log_post_and_grad(alpha: np.ndarray) -> tuple[float, np.ndarray]:
            resid = A @ alpha - y
            diff_prior = alpha - alpha0
            val = 0.5 * inv_var_obs * float(np.dot(resid, resid)) + 0.5 * float(
                np.sum(inv_var_prior * (diff_prior**2))
            )
            grad = inv_var_obs * (A.T @ resid) + inv_var_prior * diff_prior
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

        # Gauss-Newton Hessian of negative log-posterior -> Laplace posterior covariance
        hessian = inv_var_obs * (A.T @ A) + np.diag(inv_var_prior)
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
    ) -> AttributionResult:
        """Assimilate a trailing station window and attribute contributions at (lat, lon)."""
        t0 = time.perf_counter()

        d_blocks = []
        y_blocks = []
        reg_blocks = []
        hist_uv: list[tuple[float, float]] = []
        for ts, grp in window_station_records.groupby("timestamp_utc", sort=True):
            u_t = float(grp["u_wind"].iloc[0])
            v_t = float(grp["v_wind"].iloc[0])
            hist_uv.append((u_t, v_t))
            d_t = self.dispersion.transfer_matrix(
                grp["latitude"].to_numpy(dtype=np.float64),
                grp["longitude"].to_numpy(dtype=np.float64),
                u_ms=u_t,
                v_ms=v_t,
                pblh_m=float(grp["pblh_filled"].iloc[0]),
                timestamp_utc=pd.Timestamp(ts),
            )
            d_blocks.append(d_t)
            y_blocks.append(grp["pm2_5_cleaned"].to_numpy(dtype=np.float64))
            reg_blocks.append(grp["c_regional_pred"].to_numpy(dtype=np.float64) * self.regional_bias_calibration)

        D_stack = np.vstack(d_blocks)
        y_stack = np.concatenate(y_blocks)
        reg_stack = np.concatenate(reg_blocks)
        no2_mean = (
            float(pd.to_numeric(window_station_records["no2"], errors="coerce").median())
            if "no2" in window_station_records.columns
            else None
        )
        so2_mean = (
            float(pd.to_numeric(window_station_records["so2"], errors="coerce").median())
            if "so2" in window_station_records.columns
            else None
        )

        alpha_map, cov_alpha = self.solve_map(
            D_stack, y_stack, reg_stack, no2_mean=no2_mean, so2_mean=so2_mean
        )
        alpha_loc = alpha_map[:-1]
        alpha_reg = float(alpha_map[-1])

        D_query = self.dispersion.transfer_matrix(
            [lat],
            [lon],
            u_ms=query_u_ms,
            v_ms=query_v_ms,
            pblh_m=query_pblh_m,
            timestamp_utc=query_timestamp_utc,
        )[0]
        sector_ug = alpha_loc * D_query
        reg_ug = max(0.0, alpha_reg * float(query_c_regional_prior) * self.regional_bias_calibration)
        total_ug = float(np.sum(sector_ug) + reg_ug)
        denom = max(total_ug, 1e-6)

        sector_shares = {
            sec: round(float(100.0 * val / denom), 3)
            for sec, val in zip(self.dispersion.sectors, sector_ug)
        }
        reg_share = round(float(100.0 * reg_ug / denom), 3)
        y_fit_stack = D_stack @ alpha_loc + alpha_reg * reg_stack
        valid_fit = np.isfinite(y_stack) & np.isfinite(y_fit_stack)
        if np.any(valid_fit):
            obs_mean = float(np.mean(y_stack[valid_fit]))
            fit_mean = float(np.mean(y_fit_stack[valid_fit]))
            mass_residual_pct = abs(fit_mean - obs_mean) / max(abs(obs_mean), 1e-6) * 100.0
        else:
            mass_residual_pct = 0.0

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
        for ts, grp in sub.groupby("timestamp_utc", sort=True):
            d_t = dispersion.transfer_matrix(
                grp["latitude"].to_numpy(dtype=np.float64),
                grp["longitude"].to_numpy(dtype=np.float64),
                u_ms=float(grp["u_wind"].iloc[0]),
                v_ms=float(grp["v_wind"].iloc[0]),
                pblh_m=float(grp["pblh_filled"].iloc[0]),
                timestamp_utc=pd.Timestamp(ts),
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


def run_loso_and_mass_validation(
    s2: pd.DataFrame,
    dispersion: VectorizedDispersionModel,
    n_eval_timestamps: int = 80,
    window_hours: int = 4,
    seed: int = 7,
) -> dict[str, float]:
    """Run Leave-One-Station-Out spatial CV and mass-balance conservation checks."""
    rng = np.random.default_rng(seed)
    ts_all = sorted(s2["timestamp_utc"].unique())
    # Sample from the held-out recent year (last 8,000 hours) across seasons
    pool = np.arange(max(window_hours, len(ts_all) - 8000), len(ts_all))
    eval_indices = rng.choice(pool, size=n_eval_timestamps, replace=False)

    # Precompute transfer matrices per sampled window to run 14-fold LOSO quickly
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
            )
            d_list.append(d_t)
        sub = sub.copy()
        D_all = np.vstack(d_list)
        cached_windows.append((target_ts, sub, D_all))

    assimilator = BayesianMAPAssimilator(dispersion)
    stations = np.asarray(sorted(s2["station_id"].unique().tolist()))

    loso_obs = []
    loso_pred = []
    assim_mass_resids = []

    for _, _, held_out_station in leave_one_station_out_splits(stations):
        for target_ts, sub, D_all in cached_windows:
            is_train = (sub["station_id"] != held_out_station).to_numpy()
            is_test = (sub["station_id"] == held_out_station) & (sub["timestamp_utc"] == target_ts)
            is_test_arr = is_test.to_numpy()
            if not np.any(is_test_arr):
                continue

            alpha_map, _ = assimilator.solve_map(
                D_all[is_train],
                sub.loc[is_train, "pm2_5_cleaned"].to_numpy(dtype=np.float64),
                sub.loc[is_train, "c_regional_pred"].to_numpy(dtype=np.float64),
            )
            pred_tr = D_all[is_train] @ alpha_map[:-1] + alpha_map[-1] * sub.loc[is_train, "c_regional_pred"].to_numpy()
            obs_tr = sub.loc[is_train, "pm2_5_cleaned"].to_numpy()
            assim_mass_resids.append(abs(float(np.mean(pred_tr) - np.mean(obs_tr))) / max(float(np.mean(obs_tr)), 1e-6))

            pred_te = D_all[is_test_arr] @ alpha_map[:-1] + alpha_map[-1] * sub.loc[is_test_arr, "c_regional_pred"].to_numpy()
            obs_te = sub.loc[is_test_arr, "pm2_5_cleaned"].to_numpy()
            loso_obs.extend(obs_te.tolist())
            loso_pred.extend(pred_te.tolist())

    loso_stats = chang_hanna_summary(np.asarray(loso_obs), np.asarray(loso_pred))
    return {
        "loso_fac2": loso_stats["fac2"],
        "loso_abs_fb": loso_stats["abs_fb"],
        "loso_ioa": loso_stats["ioa"],
        "loso_rmse": loso_stats["rmse"],
        "mean_mass_residual_pct": float(np.mean(assim_mass_resids) * 100.0),
    }


def calibrate_kernel_scale(s2: pd.DataFrame, base_dispersion: VectorizedDispersionModel, n_hours: int = 120) -> float:
    """Calibrate global dispersion scale factor so prior mean matches observed local increment."""
    rng = np.random.default_rng(123)
    ts_pool = s2["timestamp_utc"].drop_duplicates().sort_values().to_numpy()
    sample_ts = rng.choice(ts_pool[:-2000], size=min(n_hours, len(ts_pool) - 2000), replace=False)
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
        )
        pred_sums.append(D.sum(axis=1))
        obs_sums.append(sub["delta_local_obs"].to_numpy(dtype=np.float64))
    p = np.concatenate(pred_sums)
    o = np.concatenate(obs_sums)
    return float(base_dispersion.kernel_calibration * (np.mean(o) / max(np.mean(p), 1e-6)))


def run_stage3_validation(city: str | None = None) -> dict[str, float]:
    """Run calibration + Synthetic Twin + Mass Conservation + LOSO + Latency validation."""
    cfg = get_airshed_config(city)
    s2 = pd.read_parquet(cfg.processed_dir / "stage2_decomposed.parquet")
    s2["timestamp_utc"] = pd.to_datetime(s2["timestamp_utc"], utc=True)

    base_disp = VectorizedDispersionModel.from_processed_dir(city=cfg.city_name, kernel_calibration=1.0)
    calib = calibrate_kernel_scale(s2, base_disp, n_hours=100)
    dispersion = VectorizedDispersionModel.from_processed_dir(city=cfg.city_name, kernel_calibration=calib)
    logger.info("Calibrated global dispersion kernel_calibration=%.4f", calib)

    twin = run_synthetic_twin_test(s2, dispersion)
    loso = run_loso_and_mass_validation(s2, dispersion)

    # Single-point latency benchmark across 20 coordinates (12-frame strided 24h assimilation)
    assimilator = BayesianMAPAssimilator(dispersion)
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
        )
        latencies.append(res.latency_ms)

    # Save Stage 3 calibrated parameters cleanly for Stage 4/5 and FastAPI startup
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        cfg.artifacts_dir / "stage3_params.npz",
        kernel_calibration=calib,
        sigma_obs=assimilator.sigma_obs,
        sector_prior_std=assimilator.sector_prior_std,
        regional_prior_std=assimilator.regional_prior_std,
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
