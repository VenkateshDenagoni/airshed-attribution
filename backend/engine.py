"""In-memory runtime engine preloading Parquet priors and Stages 1-5 artifacts for <500 ms API."""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.config import AirshedConfig, get_airshed_config
from ml.ingestion.load_priors import SECTORS
from ml.ingestion.spatial_index import AirshedSpatialIndex, latlon_to_local_km
from ml.stage3_physics_bayes.dispersion_kernel import VectorizedDispersionModel
from ml.stage3_physics_bayes.map_assimilator import BayesianMAPAssimilator
from ml.stage4_surrogate.pmf_surrogate import (
    POLICY_GROUPS,
    UE_SECTOR_TO_GROUP,
    PerSectorSurrogate,
)
from ml.stage4_surrogate.scenario_engine import (
    compute_cpcb_pm25_aqi,
    simulate_policy_scenario,
)
from ml.stage5_explainability.shap_explainer import Stage5ShapExplainer
from ml.stage5_explainability.uncertainty import compute_sankey_error_bands

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

GROUP_DISPLAY_NAMES: dict[str, str] = {
    "regional": "Regional Drift",
    "transport": "Transport",
    "industry": "Industry",
    "dust": "Dust & Construction",
    "waste": "Open Waste Burning",
    "dgset": "DG Sets",
    "residential": "Residential Cooking/Heating",
    "bricks": "Brick Kilns",
}

POLLUTANT_NODES: tuple[str, ...] = (
    "Primary Fine PM (FPRM)",
    "Elemental Carbon (PEC/BC)",
    "Organic Aerosol (POA)",
    "Secondary Regional Aerosols",
)


class AirshedEngine:
    """Singleton inference engine holding preloaded grids, Stage 2-5 models, and spatial index."""

    def __init__(self, city: str | None = None) -> None:
        self.cfg: AirshedConfig = get_airshed_config(city)
        self.grid_df = pd.read_parquet(PROCESSED_DIR / "airshed_grid.parquet")
        self.spatial_idx = AirshedSpatialIndex(
            self.grid_df, ref_lat=self.cfg.center_lat, ref_lon=self.cfg.center_lon
        )

        pts_path = PROCESSED_DIR / "point_sources.parquet"
        firms_path = PROCESSED_DIR / "firms_fires.parquet"
        self.point_sources_df = pd.read_parquet(pts_path) if pts_path.exists() else pd.DataFrame()
        self.firms_df = pd.read_parquet(firms_path) if firms_path.exists() else pd.DataFrame()

        # Precompute grid heatmap summary (3,600 rows) + per-cell sector table for fast point queries
        self.grid_heatmap = (
            self.grid_df.groupby(["grid_id", "midlong", "midlat"], as_index=False)["pm2_5_tpy"]
            .sum()
        )
        self.grid_sector_piv = self.grid_df.pivot_table(
            index="grid_id", columns="sector", values="pm2_5_tpy", aggfunc="sum", fill_value=0.0
        )
        self.cell_coords_km = self.spatial_idx.coords_km
        self.cell_pm25_vec = (
            self.grid_heatmap.set_index("grid_id")
            .reindex(self.spatial_idx.cells["grid_id"])["pm2_5_tpy"]
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
        )

        # Compute FPRM / PEC / POA species split per policy group from UrbanEmissions grid
        self.group_species_fracs = self._compute_group_species_fractions()

        # Load recent Stage 2 decomposed history (keep last 14 days in fast RAM for interactive queries)
        s2_path = PROCESSED_DIR / "stage2_decomposed.parquet"
        s2_full = pd.read_parquet(s2_path)
        s2_full["timestamp_utc"] = pd.to_datetime(s2_full["timestamp_utc"], utc=True)
        cutoff = s2_full["timestamp_utc"].max() - pd.Timedelta(days=14)
        self.recent_panel = s2_full[s2_full["timestamp_utc"] >= cutoff].sort_values(
            ["timestamp_utc", "station_id"]
        ).reset_index(drop=True)
        self.available_timestamps = sorted(self.recent_panel["timestamp_utc"].unique())

        cleaned_path = PROCESSED_DIR / "cleaned_stations.parquet"
        if cleaned_path.exists():
            cleaned_tail = pd.read_parquet(cleaned_path, columns=["imputed_mask"])
            self.repaired_fraction = float(cleaned_tail["imputed_mask"].mean())
        else:
            self.repaired_fraction = 0.0

        # Preload Stage 3 dispersion & Bayesian MAP assimilator
        s3_path = ARTIFACTS_DIR / "stage3_params.npz"
        calib = float(np.load(s3_path)["kernel_calibration"]) if s3_path.exists() else 0.3887
        self.dispersion = VectorizedDispersionModel(
            grid_df=self.grid_df,
            point_sources_df=self.point_sources_df,
            firms_df=self.firms_df,
            city=self.cfg.city_name,
            kernel_calibration=calib,
        )
        self.assimilator = BayesianMAPAssimilator(self.dispersion)

        # Preload Stage 4 surrogate & Stage 5 cached TreeSHAP explainers
        s4_path = ARTIFACTS_DIR / "stage4_surrogate.joblib"
        self.surrogate = PerSectorSurrogate.load(s4_path) if s4_path.exists() else None
        self.shap_explainer = Stage5ShapExplainer(self.surrogate) if self.surrogate is not None else None

        # Precompute station summary list for /api/health
        latest_ts = self.available_timestamps[-1]
        latest_rows = self.recent_panel[self.recent_panel["timestamp_utc"] == latest_ts]
        self.latest_stations = [
            {
                "station_id": str(r["station_id"]),
                "latitude": float(r["latitude"]),
                "longitude": float(r["longitude"]),
                "pm2_5_cleaned": round(float(r["pm2_5_cleaned"]), 2),
                "c_regional_pred": round(float(r["c_regional_pred"]), 2),
            }
            for _, r in latest_rows.iterrows()
        ]
        logger.info(
            "AirshedEngine ready: city=%s, cells=%d, recent_hours=%d, surrogate=%s",
            self.cfg.city_name,
            len(self.grid_heatmap),
            len(self.available_timestamps),
            self.surrogate is not None,
        )

    def _compute_group_species_fractions(self) -> dict[str, tuple[float, float, float]]:
        fracs: dict[str, tuple[float, float, float]] = {}
        df = self.grid_df.copy()
        df["grp"] = df["sector"].map(UE_SECTOR_TO_GROUP)
        grp_sum = df.groupby("grp")[["FPRM", "PEC", "POA"]].sum()
        for grp in POLICY_GROUPS:
            if grp == "regional" or grp not in grp_sum.index:
                fracs[grp] = (0.0, 0.0, 0.0)
                continue
            r = grp_sum.loc[grp]
            tot = max(float(r["FPRM"] + r["PEC"] + r["POA"]), 1e-6)
            fracs[grp] = (float(r["FPRM"]) / tot, float(r["PEC"]) / tot, float(r["POA"]) / tot)
        return fracs

    def _resolve_timestamp(self, timestamp_utc: str | None) -> pd.Timestamp:
        if not timestamp_utc:
            return pd.Timestamp(self.available_timestamps[-1])
        req = pd.to_datetime(timestamp_utc, utc=True)
        ts_arr = pd.DatetimeIndex(self.available_timestamps)
        idx = int(np.argmin(np.abs((ts_arr - req).total_seconds())))
        return pd.Timestamp(self.available_timestamps[idx])

    def _build_surrogate_feature_row(
        self,
        lat: float,
        lon: float,
        meteo_row: pd.Series,
        target_ts: pd.Timestamp,
    ) -> dict[str, float]:
        nearest = self.spatial_idx.nearest_cell(lat, lon)
        ring = self.spatial_idx.cells_within_radius(lat, lon, radius_km=3.5)
        ring_ids = ring["grid_id"].tolist()
        ring_sec = self.grid_sector_piv.reindex(ring_ids).fillna(0.0)
        cell_pm = float(self.grid_heatmap.loc[self.grid_heatmap["grid_id"] == nearest["grid_id"], "pm2_5_tpy"].sum())

        qx_km, qy_km = latlon_to_local_km(lat, lon, ref_lat=self.cfg.center_lat, ref_lon=self.cfg.center_lon)
        u = float(meteo_row["u_wind"])
        v = float(meteo_row["v_wind"])
        spd = math.hypot(u, v)
        ux = (-u / spd) if spd > 0.2 else 0.0
        uy = (-v / spd) if spd > 0.2 else 0.0
        px = float(qx_km) + 2.0 * ux
        py = float(qy_km) + 2.0 * uy
        d2 = (px - self.cell_coords_km[:, 0]) ** 2 + (py - self.cell_coords_km[:, 1]) ** 2
        upwind_3km = float(np.log1p(np.exp(-d2 / (2.0 * 2.5**2)) @ self.cell_pm25_vec))

        hour = target_ts.hour
        doy = target_ts.day_of_year
        pblh = float(meteo_row["pblh_filled"])
        ws = float(meteo_row["wind_speed_10m"])

        return {
            "latitude": float(lat),
            "longitude": float(lon),
            "u_wind": u,
            "v_wind": v,
            "wind_speed_10m": ws,
            "pblh_filled": pblh,
            "ventilation_coeff": float(np.log1p(max(ws, 0.1) * max(pblh, 20.0))),
            "temperature_2m": float(meteo_row["temperature_2m"]),
            "relative_humidity_2m": float(meteo_row["relative_humidity_2m"]),
            "precipitation": float(meteo_row["precipitation"]),
            "hour_sin": math.sin(2.0 * math.pi * hour / 24.0),
            "hour_cos": math.cos(2.0 * math.pi * hour / 24.0),
            "doy_sin": math.sin(2.0 * math.pi * doy / 365.25),
            "doy_cos": math.cos(2.0 * math.pi * doy / 365.25),
            "is_weekend": float(target_ts.day_of_week >= 5),
            "prior_cell_pm25": cell_pm,
            "prior_3km_pm25": float(ring_sec.to_numpy().sum()),
            "prior_3km_road": float(ring_sec.get("road", pd.Series(0.0)).sum()),
            "prior_3km_ind": float(
                ring_sec.get("indlight", pd.Series(0.0)).sum()
                + ring_sec.get("indheavy", pd.Series(0.0)).sum()
            ),
            "prior_3km_dust": float(
                ring_sec.get("dust", pd.Series(0.0)).sum()
                + ring_sec.get("const", pd.Series(0.0)).sum()
            ),
            "prior_3km_waste": float(ring_sec.get("waste", pd.Series(0.0)).sum()),
            "upwind_3km_pm25": upwind_3km,
            "c_regional_pred": float(meteo_row["c_regional_pred"]),
        }

    def _build_sankey(
        self,
        group_ug: dict[str, float],
        error_bands: dict[str, dict[str, float]],
        shap_drivers: dict[str, list[dict[str, Any]]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Construct 3-tier Sankey graph: Sources -> Pollutants -> Area AQI."""
        total_pm = max(sum(group_ug.values()), 1e-6)
        aqi, aqi_cat = compute_cpcb_pm25_aqi(total_pm)
        area_node = f"Area PM2.5 (AQI {aqi} · {aqi_cat})"

        pollutant_totals: dict[str, float] = {p: 0.0 for p in POLLUTANT_NODES}
        links: list[dict[str, Any]] = []
        nodes: list[dict[str, Any]] = []

        for grp in POLICY_GROUPS:
            val = max(0.0, float(group_ug.get(grp, 0.0)))
            if val < 0.02:
                continue
            band = error_bands[grp]
            src_label = GROUP_DISPLAY_NAMES[grp]
            nodes.append(
                {
                    "name": src_label,
                    "category": "source",
                    "value": round(val, 2),
                    "plus_minus_pct": band["plus_minus_pct"],
                    "ci_low_ug": band["ci_low_ug"],
                    "ci_high_ug": band["ci_high_ug"],
                }
            )
            drivers = shap_drivers.get(grp, [])

            if grp == "regional":
                target = "Secondary Regional Aerosols"
                pollutant_totals[target] += val
                links.append(
                    {
                        "source": src_label,
                        "target": target,
                        "value": round(val, 3),
                        "source_key": grp,
                        "plus_minus_pct": band["plus_minus_pct"],
                        "ci_low_ug": band["ci_low_ug"],
                        "ci_high_ug": band["ci_high_ug"],
                        "drivers": drivers,
                    }
                )
            else:
                f_fprm, f_pec, f_poa = self.group_species_fracs[grp]
                for target, frac in (
                    ("Primary Fine PM (FPRM)", f_fprm),
                    ("Elemental Carbon (PEC/BC)", f_pec),
                    ("Organic Aerosol (POA)", f_poa),
                ):
                    flow = val * frac
                    if flow < 0.01:
                        continue
                    pollutant_totals[target] += flow
                    links.append(
                        {
                            "source": src_label,
                            "target": target,
                            "value": round(flow, 3),
                            "source_key": grp,
                            "plus_minus_pct": band["plus_minus_pct"],
                            "ci_low_ug": round(band["ci_low_ug"] * frac, 3),
                            "ci_high_ug": round(band["ci_high_ug"] * frac, 3),
                            "drivers": drivers,
                        }
                    )

        for pol_name, pol_val in pollutant_totals.items():
            if pol_val < 0.02:
                continue
            nodes.append({"name": pol_name, "category": "pollutant", "value": round(pol_val, 2)})
            links.append(
                {
                    "source": pol_name,
                    "target": area_node,
                    "value": round(pol_val, 3),
                    "source_key": "pollutant",
                    "plus_minus_pct": 11.0,
                    "ci_low_ug": round(pol_val * 0.89, 3),
                    "ci_high_ug": round(pol_val * 1.11, 3),
                    "drivers": [],
                }
            )

        nodes.append({"name": area_node, "category": "aqi", "value": round(total_pm, 2)})
        return nodes, links

    def attribute(self, lat: float, lon: float, timestamp_utc: str | None = None) -> dict[str, Any]:
        """Run Stages 3-5 end-to-end for a clicked coordinate in <500 ms."""
        t0 = time.perf_counter()
        target_ts = self._resolve_timestamp(timestamp_utc)
        ts_idx = self.available_timestamps.index(target_ts)
        start_idx = max(0, ts_idx - 22)
        win_ts = self.available_timestamps[start_idx : ts_idx + 1 : 2]
        if target_ts not in win_ts:
            win_ts = [*win_ts[:-1], target_ts] if win_ts else [target_ts]

        win_df = self.recent_panel[self.recent_panel["timestamp_utc"].isin(win_ts)]
        last_rows = win_df[win_df["timestamp_utc"] == target_ts]
        meteo_row = last_rows.iloc[0]

        u_ms = float(meteo_row["u_wind"])
        v_ms = float(meteo_row["v_wind"])
        pblh_m = float(meteo_row["pblh_filled"])
        wind_spd = float(meteo_row["wind_speed_10m"])
        wind_dir = float((math.degrees(math.atan2(-u_ms, -v_ms)) + 360.0) % 360.0)

        stage3_res = self.assimilator.attribute_point(
            lat=lat,
            lon=lon,
            window_station_records=win_df,
            query_u_ms=u_ms,
            query_v_ms=v_ms,
            query_pblh_m=pblh_m,
            query_timestamp_utc=target_ts,
            query_c_regional_prior=float(meteo_row["c_regional_pred"]),
        )

        # Group Stage 3 12-sector attribution into canonical 8 policy/Sankey groups
        group_ug: dict[str, float] = {g: 0.0 for g in POLICY_GROUPS}
        for sec, val in zip(SECTORS, stage3_res.sector_ug_m3):
            group_ug[UE_SECTOR_TO_GROUP[sec]] += float(val)
        group_ug["regional"] = float(stage3_res.regional_ug_m3)

        # Stage 4 surrogate features + Stage 5 TreeSHAP drivers
        feat_row = self._build_surrogate_feature_row(lat, lon, meteo_row, target_ts)
        shap_drivers: dict[str, list[dict[str, Any]]] = {}
        if self.shap_explainer is not None:
            shap_drivers, _ = self.shap_explainer.explain_point(feat_row, top_k=3)

        # Stage 5 credible bands propagating Stage 3 Laplace covariance
        d_query_12 = self.dispersion.transfer_matrix(
            [lat], [lon], u_ms=u_ms, v_ms=v_ms, pblh_m=pblh_m, timestamp_utc=target_ts
        )[0]
        error_bands = compute_sankey_error_bands(
            group_ug,
            cov_alpha=stage3_res.cov_alpha,
            sector_d_12=d_query_12,
            c_regional_prior=float(meteo_row["c_regional_pred"]),
        )
        sankey_nodes, sankey_links = self._build_sankey(group_ug, error_bands, shap_drivers)

        total_ug = float(sum(group_ug.values()))
        reg_ug = float(group_ug["regional"])
        local_ug = max(0.0, total_ug - reg_ug)
        aqi, aqi_cat = compute_cpcb_pm25_aqi(total_ug)
        nearest = self.spatial_idx.nearest_cell(lat, lon)
        shares_pct = {
            g: round(100.0 * group_ug[g] / max(total_ug, 1e-6), 2) for g in POLICY_GROUPS
        }

        return {
            "city": self.cfg.city_name,
            "timestamp_utc": target_ts.isoformat(),
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "nearest_grid_id": str(nearest["grid_id"]),
            "data_mode": "historical_cached",
            "total_pm25_ug": round(total_ug, 2),
            "regional_pm25_ug": round(reg_ug, 2),
            "local_pm25_ug": round(local_ug, 2),
            "aqi": aqi,
            "aqi_category": aqi_cat,
            "mass_residual_pct": round(stage3_res.mass_residual_pct, 4),
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "wind_speed_ms": round(wind_spd, 2),
            "wind_direction_deg": round(wind_dir, 1),
            "u_wind": round(u_ms, 2),
            "v_wind": round(v_ms, 2),
            "pblh_m": round(pblh_m, 1),
            "sector_shares_ug": {k: round(v, 3) for k, v in group_ug.items()},
            "sector_shares_pct": shares_pct,
            "error_bands": error_bands,
            "shap_drivers": shap_drivers,
            "sankey_nodes": sankey_nodes,
            "sankey_links": sankey_links,
            "upwind_plume_geojson": stage3_res.upwind_plume_geojson,
        }

    def simulate(
        self,
        lat: float,
        lon: float,
        multipliers: dict[str, float],
        timestamp_utc: str | None = None,
    ) -> dict[str, Any]:
        """Run Stage 4 fast surrogate + policy mitigation sliders in <50 ms."""
        t0 = time.perf_counter()
        target_ts = self._resolve_timestamp(timestamp_utc)
        meteo_row = self.recent_panel[self.recent_panel["timestamp_utc"] == target_ts].iloc[0]

        if self.surrogate is not None:
            feat_row = self._build_surrogate_feature_row(lat, lon, meteo_row, target_ts)
            baseline_ug, _ = self.surrogate.predict_single(feat_row)
            shap_drivers, _ = (
                self.shap_explainer.explain_point(feat_row, top_k=3)
                if self.shap_explainer is not None
                else ({}, 0.0)
            )
        else:
            attr = self.attribute(lat=lat, lon=lon, timestamp_utc=target_ts.isoformat())
            baseline_ug = attr["sector_shares_ug"]
            shap_drivers = attr["shap_drivers"]

        scenario = simulate_policy_scenario(baseline_ug, multipliers)
        error_bands = compute_sankey_error_bands(scenario.simulated_sectors_ug)
        sankey_nodes, sankey_links = self._build_sankey(
            scenario.simulated_sectors_ug, error_bands, shap_drivers
        )

        return {
            "city": self.cfg.city_name,
            "timestamp_utc": target_ts.isoformat(),
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "baseline_pm25": scenario.baseline_pm25,
            "simulated_pm25": scenario.simulated_pm25,
            "delta_pm25": scenario.delta_pm25,
            "delta_pct": scenario.delta_pct,
            "baseline_aqi": scenario.baseline_aqi,
            "baseline_category": scenario.baseline_category,
            "simulated_aqi": scenario.simulated_aqi,
            "simulated_category": scenario.simulated_category,
            "delta_aqi": scenario.delta_aqi,
            "baseline_sectors_ug": scenario.baseline_sectors_ug,
            "simulated_sectors_ug": scenario.simulated_sectors_ug,
            "sankey_nodes": sankey_nodes,
            "sankey_links": sankey_links,
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def health(self) -> dict[str, Any]:
        """Return sensor freshness, repaired fraction, map heat grid, and point sources."""
        pts = []
        if not self.point_sources_df.empty:
            sub_pts = self.point_sources_df[self.point_sources_df["sourceType"] == "point-source"].head(80)
            pts = sub_pts[
                ["id", "name", "sector", "subsector", "longitude", "latitude", "emissions_tpy", "in_city_grid"]
            ].to_dict(orient="records")

        fires = []
        if not self.firms_df.empty:
            fires = (
                self.firms_df[["latitude", "longitude", "frp", "acq_date"]]
                .head(150)
                .to_dict(orient="records")
            )

        return {
            "status": "ok",
            "city": self.cfg.city_name,
            "center_lat": self.cfg.center_lat,
            "center_lon": self.cfg.center_lon,
            "grid_cells": len(self.grid_heatmap),
            "station_count": len(self.latest_stations),
            "repaired_fraction": round(self.repaired_fraction, 4),
            "data_freshness_utc": pd.Timestamp(self.available_timestamps[-1]).isoformat(),
            "artifacts_loaded": {
                "airshed_grid": not self.grid_df.empty,
                "stage3_params": (ARTIFACTS_DIR / "stage3_params.npz").exists(),
                "stage4_surrogate": self.surrogate is not None,
                "stage5_shap": self.shap_explainer is not None,
            },
            "grid_heatmap": self.grid_heatmap[["midlong", "midlat", "pm2_5_tpy"]].to_dict(orient="records"),
            "stations": self.latest_stations,
            "point_sources": pts,
            "firms_fires": fires,
        }
