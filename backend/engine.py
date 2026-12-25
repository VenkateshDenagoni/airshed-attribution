"""Unified All-India multi-city runtime engine with live rolling poller & CAMS fusion."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import time
from collections import OrderedDict
from datetime import UTC
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from scipy.spatial import cKDTree

from ml.config import (
    CITY_REGISTRY,
    ROOT_DIR,
    AirshedConfig,
    get_airshed_config,
    list_trained_cities,
)
from ml.ingestion.fetch_live import (
    CPCB_ALL_INDIA_CACHE_KEY,
    INDIA_ENV_GRID_CACHE_KEY,
    SQLiteTTLCache,
    fetch_firms_recent,
    fetch_india_wind_and_cams_grid,
    fetch_live_cpcb_all_india,
    fetch_openmeteo_air_quality,
    fetch_openmeteo_past_winds,
    fetch_openmeteo_spatial_grid,
    filter_df_inside_india,
    parse_cpcb_rss_payload,
)
from ml.ingestion.load_priors import (
    SECTORS,
    TONS_PER_YEAR_TO_UG_PER_S,
    load_climate_trace_sources,
    load_firms_fires,
)
from ml.ingestion.spatial_index import AirshedSpatialIndex, bbox_mask, latlon_to_local_km
from ml.stage1_denoiser.dae_model import SensorAttentionDAE, detect_physical_faults
from ml.stage2_background.back_trajectory import CWTGrid, build_trajectory_features
from ml.stage2_background.cwt_xgboost import REGIONAL_COLS, _add_synoptic_and_calendar_features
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
from ml.stage5_explainability.uncertainty import (
    _GROUP_TO_UE_INDICES,
    compute_sankey_error_bands,
)

logger = logging.getLogger(__name__)

GROUP_DISPLAY_NAMES: dict[str, str] = {
    "regional": "Regional Drift",
    "transport": "Transport",
    "industry": "Industry",
    "dust": "Dust & Const.",
    "waste": "Waste Burning",
    "dgset": "DG Sets",
    "residential": "Residential",
    "bricks": "Brick Kilns",
}

POLLUTANT_NODES: tuple[str, ...] = (
    "Primary Fine PM",
    "Black Carbon (EC)",
    "Organic PM (POA)",
    "Secondary Aerosols",
)

_NATIONAL_GROUP_FRACS: dict[str, tuple[float, float, float]] = {
    "transport": (0.42, 0.34, 0.24),
    "industry": (0.52, 0.22, 0.26),
    "dust": (0.84, 0.04, 0.12),
    "waste": (0.28, 0.18, 0.54),
    "dgset": (0.36, 0.42, 0.22),
    "residential": (0.34, 0.20, 0.46),
    "bricks": (0.48, 0.28, 0.24),
}

CPCB_SNAPSHOT_PATH = ROOT_DIR / "data" / "raw" / "cpcb_openaq" / "cpcb_live_snapshot.json"

_AQI_ADVISORIES: dict[str, tuple[str, str]] = {
    "Good": (
        "Minimal health impact across all groups.",
        "Ideal conditions for outdoor activity and natural ventilation.",
    ),
    "Satisfactory": (
        "Minor breathing discomfort possible for ultra-sensitive individuals.",
        "Normal outdoor activity is fine; sensitive asthmatics should keep inhalers handy.",
    ),
    "Moderate": (
        "Breathing discomfort likely for people with asthma, lung, or heart conditions.",
        "Limit prolonged heavy outdoor exertion near busy highways or dust corridors.",
    ),
    "Poor": (
        "Breathing discomfort to most people on prolonged exposure.",
        "Move strenuous workouts indoors; sensitive groups and elderly should wear N95 masks outdoors.",
    ),
    "Very Poor": (
        "Respiratory illness risk on prolonged exposure across general population.",
        "Avoid outdoor exercise; run HEPA filtration indoors and seal drafts during morning peaks.",
    ),
    "Severe": (
        "Affects healthy people and seriously impacts those with existing respiratory/heart disease.",
        "Stay indoors with air purification if available; wear well-fitted N95/FFP2 masks outside.",
    ),
}


def _bearing_label(from_lat: float, from_lon: float, to_lat: float, to_lon: float) -> str:
    """Compass bearing of source ``(to_lat, to_lon)`` relative to receptor ``(from_lat, from_lon)``."""
    dx = (to_lon - from_lon) * math.cos(math.radians(from_lat))
    dy = to_lat - from_lat
    deg = (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0
    dirs = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
    return dirs[int((deg + 22.5) // 45.0) % 8]


def _point_in_ring(lat: float, lon: float, ring: list[list[float]] | None) -> bool:
    if not ring or len(ring) < 3:
        return False
    inside = False
    j = len(ring) - 1
    for i, pt in enumerate(ring):
        xi, yi = pt[0], pt[1]
        xj, yj = ring[j][0], ring[j][1]
        if (yi > lat) != (yj > lat) and lon < (xj - xi) * (lat - yi) / (yj - yi + 1e-12) + xi:
            inside = not inside
        j = i
    return inside


def _infer_regime(
    ts_utc: pd.Timestamp | None, precip_mm_h: float | None, pblh_m: float
) -> str:
    month = int(ts_utc.month) if ts_utc is not None else 1
    rain = float(precip_mm_h) if precip_mm_h is not None and np.isfinite(precip_mm_h) else 0.0
    if month in (6, 7, 8, 9) or rain > 0.2:
        return "monsoon"
    if month in (11, 12, 1, 2) or pblh_m < 280.0:
        return "winter_inversion"
    return "normal"


def _extract_upwind_culprits(
    lat: float,
    lon: float,
    plume_geo: dict[str, Any],
    point_sources_df: pd.DataFrame,
    firms_df: pd.DataFrame,
    limit: int = 4,
    target_ts: pd.Timestamp | None = None,
) -> list[dict[str, Any]]:
    """Rank top Climate TRACE plants & FIRMS fires impacting (lat, lon) via plume footprint."""
    ring = (plume_geo.get("geometry") or {}).get("coordinates", [[]])[0]
    candidates: list[tuple[float, dict[str, Any]]] = []

    if not point_sources_df.empty:
        sub = point_sources_df
        if "sourceType" in sub.columns:
            pts_only = sub[sub["sourceType"] == "point-source"]
            if not pts_only.empty:
                sub = pts_only
        dx, dy = latlon_to_local_km(
            sub["latitude"].to_numpy(dtype=np.float64),
            sub["longitude"].to_numpy(dtype=np.float64),
            ref_lat=lat,
            ref_lon=lon,
        )
        dists = np.hypot(dx, dy)
        near_idx = np.where(dists <= 55.0)[0]
        for idx in near_idx:
            row = sub.iloc[int(idx)]
            d_km = float(dists[int(idx)])
            r_lat = float(row["latitude"])
            r_lon = float(row["longitude"])
            in_plume = _point_in_ring(r_lat, r_lon, ring)
            tpy = float(row.get("emissions_tpy", 0.0))
            score = (3.5 if in_plume else 1.0) * math.log1p(tpy) / max(d_km, 0.8)
            candidates.append(
                (
                    score,
                    {
                        "name": str(row.get("name", "Industrial Facility")),
                        "kind": "factory",
                        "sector": str(row.get("sector", "industry")),
                        "distance_km": round(d_km, 1),
                        "bearing": _bearing_label(lat, lon, r_lat, r_lon),
                        "inside_plume": in_plume,
                        "intensity_label": f"{tpy:.0f} t/yr PM2.5",
                        "latitude": round(r_lat, 5),
                        "longitude": round(r_lon, 5),
                    },
                )
            )

    if not firms_df.empty:
        f_sub = firms_df
        fire_age_vec: np.ndarray | None = None
        if target_ts is not None and "acq_date" in f_sub.columns:
            t_ref = pd.Timestamp(target_ts)
            if t_ref.tzinfo is None:
                t_ref = t_ref.tz_localize("UTC")
            date_s = f_sub["acq_date"].astype(str).str.strip()
            if "acq_time" in f_sub.columns:
                time_s = (
                    f_sub["acq_time"]
                    .astype(str)
                    .str.replace(".0", "", regex=False)
                    .str.strip()
                    .str.zfill(4)
                )
                f_dt = pd.to_datetime(
                    date_s + " " + time_s.str.slice(0, 2) + ":" + time_s.str.slice(2, 4),
                    format="%Y-%m-%d %H:%M",
                    utc=True,
                    errors="coerce",
                )
            else:
                f_dt = pd.to_datetime(date_s, utc=True, errors="coerce")
            dt_h = (t_ref - f_dt).dt.total_seconds() / 3600.0
            keep = f_dt.isna() | ((dt_h >= 0.0) & (dt_h <= 96.0))
            if np.any(keep):
                f_sub = f_sub.loc[keep]
                fire_age_vec = dt_h.loc[keep].to_numpy(dtype=np.float64)
            else:
                f_sub = f_sub.iloc[0:0]

        if not f_sub.empty:
            dx, dy = latlon_to_local_km(
                f_sub["latitude"].to_numpy(dtype=np.float64),
                f_sub["longitude"].to_numpy(dtype=np.float64),
                ref_lat=lat,
                ref_lon=lon,
            )
            dists = np.hypot(dx, dy)
            near_idx = np.where(dists <= 55.0)[0]
            for idx in near_idx:
                row = f_sub.iloc[int(idx)]
                d_km = float(dists[int(idx)])
                r_lat = float(row["latitude"])
                r_lon = float(row["longitude"])
                in_plume = _point_in_ring(r_lat, r_lon, ring)
                frp = float(row.get("frp", 5.0))
                age_decay = 1.0
                if fire_age_vec is not None and np.isfinite(fire_age_vec[int(idx)]):
                    age_decay = math.exp(-max(0.0, float(fire_age_vec[int(idx)])) / 18.0)
                score = (4.0 if in_plume else 1.0) * math.log1p(frp * 4.0) * age_decay / max(d_km, 0.8)
                candidates.append(
                    (
                        score,
                        {
                            "name": f"Active Fire ({row.get('acq_date', '7d NRT')})",
                            "kind": "fire",
                            "sector": "waste burning",
                            "distance_km": round(d_km, 1),
                            "bearing": _bearing_label(lat, lon, r_lat, r_lon),
                            "inside_plume": in_plume,
                            "intensity_label": f"{frp:.1f} MW FRP",
                            "latitude": round(r_lat, 5),
                            "longitude": round(r_lon, 5),
                        },
                    )
                )

    candidates.sort(key=lambda item: item[0], reverse=True)
    deduped: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for _, item in candidates:
        key = f"{item['kind']}:{item['name'].lower()}"
        if key in seen_names:
            continue
        seen_names.add(key)
        deduped.append(item)
        if len(deduped) >= limit:
            break
    return deduped


def _opt_round(val: Any, ndigits: int = 1) -> float | None:
    """Safely convert finite numeric values to rounded floats; return None for NaN/missing."""
    if val is None:
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return round(num, ndigits) if np.isfinite(num) else None


def _parse_local_cpcb_snapshot(snap_path: Path = CPCB_SNAPSHOT_PATH) -> list[dict[str, Any]]:
    """Parse bundled All-India CPCB snapshot JSON via shared IND-AQI converter."""
    if not snap_path.exists():
        return []
    raw = json.loads(snap_path.read_text(encoding="utf-8"))
    return parse_cpcb_rss_payload(raw)


class CityContext:
    """Preloaded per-city 0.01 deg airshed grids, Stages 1-5 models, and panel history."""

    def __init__(self, city: str | None = None) -> None:
        self.cfg: AirshedConfig = get_airshed_config(city)
        proc_dir = self.cfg.processed_dir
        art_dir = self.cfg.artifacts_dir
        grid_path = proc_dir / "airshed_grid.parquet"
        s2_path = proc_dir / "stage2_decomposed.parquet"
        if not grid_path.exists() or not s2_path.exists():
            raise FileNotFoundError(
                f"Artifacts for city '{self.cfg.city_name}' are missing. "
                f"Run: python -m ml.pipeline --city {self.cfg.city_name}"
            )

        self.grid_df = pd.read_parquet(grid_path)
        self.spatial_idx = AirshedSpatialIndex(
            self.grid_df, ref_lat=self.cfg.center_lat, ref_lon=self.cfg.center_lon
        )

        pts_path = proc_dir / "point_sources.parquet"
        firms_path = proc_dir / "firms_fires.parquet"
        self.point_sources_df = pd.read_parquet(pts_path) if pts_path.exists() else pd.DataFrame()
        self.firms_df = pd.read_parquet(firms_path) if firms_path.exists() else pd.DataFrame()

        agg_cols = [c for c in ("pm2_5_tpy", "pm10_tpy", "NO2", "SO2", "CO") if c in self.grid_df.columns]
        self.grid_heatmap = (
            self.grid_df.groupby(["grid_id", "midlong", "midlat"], as_index=False)[agg_cols]
            .sum()
            .rename(columns={"NO2": "no2_tpy", "SO2": "so2_tpy", "CO": "co_tpy"})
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
        self.group_species_fracs = self._compute_group_species_fractions()

        ts_col_df = pd.read_parquet(s2_path, columns=["timestamp_utc"])
        ts_all_dt = pd.to_datetime(ts_col_df["timestamp_utc"], utc=True)
        cutoff = ts_all_dt.max() - pd.Timedelta(days=14)
        try:
            s2_full = pd.read_parquet(s2_path, filters=[("timestamp_utc", ">=", cutoff.to_pydatetime())])
        except (TypeError, ValueError, OSError):
            s2_full = pd.read_parquet(s2_path)
        s2_full["timestamp_utc"] = pd.to_datetime(s2_full["timestamp_utc"], utc=True)
        self.recent_panel = (
            s2_full[s2_full["timestamp_utc"] >= cutoff]
            .sort_values(["timestamp_utc", "station_id"])
            .reset_index(drop=True)
        )
        self.available_timestamps = sorted(self.recent_panel["timestamp_utc"].unique())

        cleaned_path = proc_dir / "cleaned_stations.parquet"
        if cleaned_path.exists():
            cleaned_tail = pd.read_parquet(cleaned_path, columns=["imputed_mask"])
            self.repaired_fraction = float(cleaned_tail["imputed_mask"].mean())
        else:
            self.repaired_fraction = 0.0

        s3_path = art_dir / "stage3_params.npz"
        self.has_stage3 = s3_path.exists()
        s3_npz = np.load(s3_path) if self.has_stage3 else None
        calib = float(s3_npz["kernel_calibration"]) if s3_npz is not None else 0.39
        krige_range = float(s3_npz["krige_range_km"]) if (s3_npz is not None and "krige_range_km" in s3_npz) else 12.0
        krige_shrink = float(s3_npz["krige_shrinkage"]) if (s3_npz is not None and "krige_shrinkage" in s3_npz) else 0.85
        tracer_baselines = (
            {
                "no2_ref": float(s3_npz["no2_ref"]),
                "so2_ref": float(s3_npz["so2_ref"]),
                "co_ref": float(s3_npz["co_ref"]),
                "pm_ratio_ref": float(s3_npz["pm_ratio_ref"]),
            }
            if (s3_npz is not None and "no2_ref" in s3_npz)
            else None
        )
        self.dispersion = VectorizedDispersionModel(
            grid_df=self.grid_df,
            point_sources_df=self.point_sources_df,
            firms_df=self.firms_df,
            city=self.cfg.city_name,
            kernel_calibration=calib,
        )
        self.assimilator = BayesianMAPAssimilator(
            self.dispersion,
            krige_range_km=krige_range,
            krige_shrinkage=krige_shrink,
            tracer_baselines=tracer_baselines,
        )

        s4_path = art_dir / "stage4_surrogate.joblib"
        self.surrogate = PerSectorSurrogate.load(s4_path) if s4_path.exists() else None
        self.shap_explainer = Stage5ShapExplainer(self.surrogate) if self.surrogate is not None else None

        # Load trained Stage 1 Attention-DAE and Stage 2 CWT + XGBoost for live runtime inference
        self.dae_model: SensorAttentionDAE | None = None
        self.dae_station_idx: dict[str, int] = {}
        self.dae_stations: list[str] = []
        self.dae_st_mean = np.array([], dtype=np.float64)
        self.dae_st_std = np.array([], dtype=np.float64)
        self.dae_window_offsets: tuple[int, ...] = (-24, -12, -6, -4, -2, -1, 0, 1, 2, 4, 6, 12, 24)
        self.dae_inv_w = np.array([], dtype=np.float64)
        dae_path = art_dir / "stage1_dae.pt"
        if dae_path.exists():
            try:
                ckpt = torch.load(dae_path, map_location="cpu", weights_only=False)
                self.dae_stations = [str(s) for s in ckpt["stations"]]
                self.dae_station_idx = {s: i for i, s in enumerate(self.dae_stations)}
                self.dae_st_mean = np.asarray(ckpt["st_mean"], dtype=np.float64)
                self.dae_st_std = np.asarray(ckpt["st_std"], dtype=np.float64)
                self.dae_window_offsets = tuple(int(v) for v in ckpt.get("window_offsets", self.dae_window_offsets))
                center_idx = self.dae_window_offsets.index(0) if 0 in self.dae_window_offsets else 6
                m_dae = SensorAttentionDAE(
                    in_features=int(ckpt["in_features"]),
                    n_stations=len(self.dae_stations),
                    n_tokens=len(self.dae_window_offsets),
                    center_idx=center_idx,
                )
                m_dae.load_state_dict(ckpt["state_dict"])
                m_dae.eval()
                self.dae_model = m_dae
                st_meta = (
                    self.recent_panel.groupby("station_id")[["latitude", "longitude"]]
                    .first()
                    .reindex(self.dae_stations)
                )
                slat = st_meta["latitude"].fillna(self.cfg.center_lat).to_numpy(dtype=np.float64)
                slon = st_meta["longitude"].fillna(self.cfg.center_lon).to_numpy(dtype=np.float64)
                sx, sy = latlon_to_local_km(slat, slon, ref_lat=self.cfg.center_lat, ref_lon=self.cfg.center_lon)
                dmat = np.hypot(sx[:, None] - sx[None, :], sy[:, None] - sy[None, :])
                inv_w = np.exp(-dmat / 10.0)
                np.fill_diagonal(inv_w, 0.0)
                self.dae_inv_w = inv_w
            except (OSError, KeyError, RuntimeError, ValueError) as exc:
                logger.warning("Skipping Stage 1 DAE runtime load for %s: %s", self.cfg.city_name, exc)
        self.has_stage1_dae = self.dae_model is not None

        self.reg_xgb: xgb.XGBRegressor | None = None
        self.cwt_grid: CWTGrid | None = None
        reg_path = art_dir / "stage2_regional_xgb.ubj"
        cwt_path = art_dir / "stage2_cwt_grid.npz"
        if reg_path.exists() and cwt_path.exists():
            try:
                reg_m = xgb.XGBRegressor()
                reg_m.load_model(reg_path)
                cwt_npz = np.load(cwt_path)
                cwt_obj = CWTGrid(
                    center_lat=self.cfg.center_lat,
                    center_lon=self.cfg.center_lon,
                    cell_deg=float(cwt_npz["cell_deg"]),
                )
                cwt_obj.lat_min = float(cwt_npz["lat_min"])
                cwt_obj.lat_max = float(cwt_npz["lat_max"])
                cwt_obj.lon_min = float(cwt_npz["lon_min"])
                cwt_obj.lon_max = float(cwt_npz["lon_max"])
                cwt_obj.cwt_grid = np.asarray(cwt_npz["cwt_grid"], dtype=np.float64)
                cwt_obj.global_mean = float(cwt_npz["global_mean"])
                self.reg_xgb = reg_m
                self.cwt_grid = cwt_obj
            except (OSError, KeyError, ValueError) as exc:
                logger.warning("Skipping Stage 2 runtime load for %s: %s", self.cfg.city_name, exc)
        self.has_stage2_regional = self.reg_xgb is not None and self.cwt_grid is not None

        latest_ts = self.available_timestamps[-1]
        latest_rows = self.recent_panel[self.recent_panel["timestamp_utc"] == latest_ts]
        self.latest_stations = [
            {
                "station_id": str(r["station_id"]),
                "latitude": float(r["latitude"]),
                "longitude": float(r["longitude"]),
                "pm2_5_cleaned": round(float(r["pm2_5_cleaned"]), 2),
                "c_regional_pred": round(float(r["c_regional_pred"]), 2),
                "pm10": _opt_round(r.get("pm10"), 1),
                "no2": _opt_round(r.get("no2"), 1),
                "so2": _opt_round(r.get("so2"), 1),
            }
            for _, r in latest_rows.iterrows()
        ]
        logger.info(
            "Loaded CityContext=%s (cells=%d, recent_hours=%d, surrogate=%s)",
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

    def repair_live_stations_with_dae(
        self,
        raw_rows: list[dict[str, Any]],
        hist_df: pd.DataFrame,
        past_winds: list[dict[str, Any]],
        target_ts: pd.Timestamp,
    ) -> dict[str, tuple[float, bool]] | None:
        """Run trained Stage 1 Spatiotemporal Attention-DAE over trailing SQLite station ticks."""
        if self.dae_model is None or not raw_rows or hist_df.empty:
            return None
        ts_col = pd.to_datetime(hist_df["timestamp_utc"], utc=True, errors="coerce")
        valid_hist = hist_df.loc[ts_col.notna()].copy()
        valid_hist["ts_dt"] = ts_col.loc[ts_col.notna()]
        if valid_hist["ts_dt"].nunique() < 3:
            return None

        n_tok = len(self.dae_window_offsets)
        n_st = len(self.dae_stations)
        pm_raw = np.full((n_tok, n_st), np.nan, dtype=np.float64)
        pm10_raw = np.full((n_tok, n_st), np.nan, dtype=np.float64)
        no2_raw = np.full((n_tok, n_st), np.nan, dtype=np.float64)

        cur_by_id = {
            str(r.get("station_id") or r.get("station_name") or ""): r
            for r in raw_rows
        }
        matched_ids = [sid for sid in cur_by_id if sid in self.dae_station_idx]
        if len(matched_ids) < 2:
            return None

        # Precompute nearest historical lookup per station for negative causal offsets
        hist_epochs = valid_hist["ts_dt"].astype("int64").to_numpy() / 1e9
        h_keys = valid_hist["station_key"].astype(str).to_numpy()
        h_pm25 = pd.to_numeric(valid_hist["pm2_5"], errors="coerce").to_numpy(dtype=np.float64)
        h_pm10 = pd.to_numeric(valid_hist["pm10"], errors="coerce").to_numpy(dtype=np.float64)
        h_no2 = pd.to_numeric(valid_hist["no2"], errors="coerce").to_numpy(dtype=np.float64)
        target_epoch = float(target_ts.timestamp())

        st_groups: dict[str, list[int]] = {}
        for idx_h, sk in enumerate(h_keys):
            if sk in self.dae_station_idx:
                st_groups.setdefault(sk, []).append(idx_h)

        # Populate token grid aligned with WINDOW_OFFSETS (future >0 clamped causally to t=0)
        unique_neg = sorted({min(off, 0) for off in self.dae_window_offsets})
        neg_cache: dict[int, int] = {}
        meteo_rows: list[dict[str, float]] = []
        w_epochs = (
            np.array([pd.to_datetime(w["timestamp_utc"], utc=True).timestamp() for w in past_winds], dtype=np.float64)
            if past_winds
            else np.array([], dtype=np.float64)
        )

        for off in unique_neg:
            t_ep = target_epoch + off * 3600.0
            slot_row = len(neg_cache)
            neg_cache[off] = slot_row
            if off == 0:
                for sid, r in cur_by_id.items():
                    j = self.dae_station_idx.get(sid)
                    if j is None:
                        continue
                    pm_raw[slot_row, j] = float(r["pm2_5"]) if r.get("pm2_5") is not None else np.nan
                    pm10_raw[slot_row, j] = float(r["pm10"]) if r.get("pm10") is not None else np.nan
                    no2_raw[slot_row, j] = float(r["no2"]) if r.get("no2") is not None else np.nan
            else:
                for sid, row_idxs in st_groups.items():
                    j = self.dae_station_idx[sid]
                    idxs = np.asarray(row_idxs, dtype=np.int64)
                    diffs = np.abs(hist_epochs[idxs] - t_ep)
                    best_k = int(np.argmin(diffs))
                    if diffs[best_k] <= 5400.0:
                        r_i = idxs[best_k]
                        pm_raw[slot_row, j] = h_pm25[r_i]
                        pm10_raw[slot_row, j] = h_pm10[r_i]
                        no2_raw[slot_row, j] = h_no2[r_i]

        tok_map = [neg_cache[min(off, 0)] for off in self.dae_window_offsets]
        pm_seq = pm_raw[tok_map].copy()
        pm10_seq = pm10_raw[tok_map]
        no2_seq = no2_raw[tok_map]

        for off in self.dae_window_offsets:
            q_ep = target_epoch + min(off, 0) * 3600.0
            if len(w_epochs):
                w_row = past_winds[int(np.argmin(np.abs(w_epochs - q_ep)))]
                u_v, v_v = float(w_row["u_wind"]), float(w_row["v_wind"])
                t_v = float(w_row.get("temperature_2m", 26.0))
                rh_v = float(w_row.get("relative_humidity_2m", 60.0))
                pr_v = float(w_row.get("precipitation", 0.0))
                pb_v = float(w_row.get("pblh_m", 500.0))
                hr = pd.to_datetime(w_row["timestamp_utc"], utc=True).hour
            else:
                u_v, v_v, t_v, rh_v, pr_v, pb_v, hr = 1.5, -0.8, 26.0, 60.0, 0.0, 500.0, target_ts.hour
            meteo_rows.append(
                {
                    "u": u_v / 3.0,
                    "v": v_v / 3.0,
                    "temp": (t_v - 26.0) / 6.0,
                    "rh": (rh_v - 60.0) / 20.0,
                    "rain": math.log1p(max(pr_v, 0.0)),
                    "pblh": (math.log1p(max(pb_v, 10.0)) - 6.3) / 0.8,
                    "hr_s": math.sin(2.0 * math.pi * hr / 24.0),
                    "hr_c": math.cos(2.0 * math.pi * hr / 24.0),
                }
            )
        meteo_mat = np.array(
            [[m["u"], m["v"], m["temp"], m["rh"], m["rain"], m["pblh"], m["hr_s"], m["hr_c"]] for m in meteo_rows],
            dtype=np.float32,
        )

        fault_mask = np.zeros_like(pm_seq, dtype=bool)
        for j in range(n_st):
            fault_mask[:, j] = detect_physical_faults(pm_seq[:, j])
        obs_mask = np.isfinite(pm_seq) & (pm_seq >= 1.5) & (pm_seq <= 900.0) & (~fault_mask)

        pm_log = np.log1p(np.clip(np.nan_to_num(pm_seq, nan=0.0), 0.0, 900.0))
        pm_z_obs = np.where(obs_mask, (pm_log - self.dae_st_mean[None, :]) / self.dae_st_std[None, :], 0.0).astype(
            np.float32
        )
        lin_raw = np.empty_like(pm_seq, dtype=np.float64)
        city_fallback = float(np.nanmedian(pm_seq[obs_mask])) if np.any(obs_mask) else 35.0
        for j in range(n_st):
            if np.any(obs_mask[:, j]):
                lin_raw[:, j] = pd.Series(np.where(obs_mask[:, j], pm_seq[:, j], np.nan)).interpolate(
                    method="linear", limit_direction="both"
                ).to_numpy()
            else:
                lin_raw[:, j] = city_fallback
        lin_z = ((np.log1p(np.clip(lin_raw, 0.0, 900.0)) - self.dae_st_mean[None, :]) / self.dae_st_std[None, :]).astype(
            np.float32
        )

        num = np.where(obs_mask, pm_z_obs, 0.0) @ self.dae_inv_w.T
        den = obs_mask.astype(np.float64) @ self.dae_inv_w.T
        peer_idw_z = np.divide(num, np.maximum(den, 1e-6), out=np.zeros_like(num), where=den > 1e-6).astype(np.float32)
        masked_z = np.where(obs_mask, pm_z_obs, np.nan)
        valid_counts = obs_mask.sum(axis=1)
        city_med_z = np.zeros(n_tok, dtype=np.float32)
        if np.any(valid_counts > 0):
            city_med_z[valid_counts > 0] = np.nanmedian(masked_z[valid_counts > 0], axis=1).astype(np.float32)
        city_med_grid = np.broadcast_to(city_med_z[:, None], (n_tok, n_st))

        pm10_z = np.where(
            obs_mask & np.isfinite(pm10_seq),
            np.clip((np.log1p(np.maximum(np.nan_to_num(pm10_seq, nan=0.0), 0.0)) - 3.9) / 0.7, -4.0, 4.0),
            0.0,
        ).astype(np.float32)
        no2_z = np.where(
            obs_mask & np.isfinite(no2_seq),
            np.clip((np.log1p(np.maximum(np.nan_to_num(no2_seq, nan=0.0), 0.0)) - 2.7) / 0.7, -4.0, 4.0),
            0.0,
        ).astype(np.float32)
        co_zero = np.zeros_like(pm10_z, dtype=np.float32)
        meteo_bcast = np.broadcast_to(meteo_mat[:, None, :], (n_tok, n_st, meteo_mat.shape[1]))

        step_feats = np.concatenate(
            [
                np.stack([pm_z_obs, obs_mask.astype(np.float32), lin_z, peer_idw_z, city_med_grid, pm10_z, no2_z, co_zero], axis=-1),
                meteo_bcast,
            ],
            axis=-1,
        ).astype(np.float32)

        center_pos = self.dae_window_offsets.index(0) if 0 in self.dae_window_offsets else 6
        s_idxs = np.array([self.dae_station_idx[sid] for sid in matched_ids], dtype=np.int64)
        bx = torch.from_numpy(np.transpose(step_feats[:, s_idxs, :], (1, 0, 2)).copy())
        bst = torch.from_numpy(s_idxs)
        banc = torch.from_numpy(lin_z[center_pos, s_idxs].copy())
        with torch.no_grad():
            z_hat, spk_logit = self.dae_model(bx, bst, banc)
        z_arr = z_hat.numpy()
        spk_arr = torch.sigmoid(spk_logit).numpy()

        out: dict[str, tuple[float, bool]] = {}
        for k_idx, sid in enumerate(matched_ids):
            st_i = int(s_idxs[k_idx])
            ug_hat = float(np.expm1(np.clip(self.dae_st_mean[st_i] + self.dae_st_std[st_i] * z_arr[k_idx], 0.0, np.log1p(900.0))))
            is_bad = (not bool(obs_mask[center_pos, st_i])) or bool(spk_arr[k_idx] >= 0.65)
            out[sid] = (round(ug_hat, 2), is_bad)
        return out

    def predict_live_regional_stage2(
        self,
        past_winds: list[dict[str, Any]],
        cleaned_city: list[dict[str, Any]],
        c_reg_obs: float,
        target_ts: pd.Timestamp,
    ) -> float:
        """Evaluate Stage 2 CWT + XGBoost regional drift predictor on trailing live winds."""
        if self.reg_xgb is None or self.cwt_grid is None or not past_winds:
            return c_reg_obs
        w_df = pd.DataFrame(past_winds).copy()
        w_df["timestamp_utc"] = pd.to_datetime(w_df["timestamp_utc"], utc=True)
        w_df = w_df[w_df["timestamp_utc"] <= target_ts].sort_values("timestamp_utc")
        if w_df.empty:
            return c_reg_obs
        if len(w_df) < 48:
            # Pad leading hours smoothly using earliest wind frame so 48h CWT horizon is well-formed
            pad_n = 48 - len(w_df)
            first_row = w_df.iloc[0].to_dict()
            pads = []
            first_ts = pd.Timestamp(first_row["timestamp_utc"])
            for p_i in range(pad_n, 0, -1):
                r_p = dict(first_row)
                r_p["timestamp_utc"] = first_ts - pd.Timedelta(hours=p_i)
                pads.append(r_p)
            w_df = pd.concat([pd.DataFrame(pads), w_df], ignore_index=True)

        u_arr = pd.to_numeric(w_df["u_wind"], errors="coerce").fillna(1.2).to_numpy(dtype=np.float64)
        v_arr = pd.to_numeric(w_df["v_wind"], errors="coerce").fillna(-0.6).to_numpy(dtype=np.float64)
        w_df["wind_speed_10m"] = np.hypot(u_arr, v_arr)
        w_df["wind_direction_10m"] = (np.degrees(np.arctan2(-u_arr, -v_arr)) + 360.0) % 360.0
        w_df["pblh_filled"] = np.clip(pd.to_numeric(w_df["pblh_m"], errors="coerce").fillna(500.0), 40.0, 2600.0)
        w_df["pblh_is_missing"] = 0.0
        for col_name, default_val in (
            ("surface_pressure", 960.0),
            ("temperature_2m", 26.0),
            ("relative_humidity_2m", 60.0),
            ("precipitation", 0.0),
        ):
            if col_name in w_df.columns:
                w_df[col_name] = pd.to_numeric(w_df[col_name], errors="coerce").fillna(default_val)
            else:
                w_df[col_name] = default_val

        traj_df, traj_lats, traj_lons = build_trajectory_features(
            w_df, point_sources=self.point_sources_df, city=self.cfg.city_name, horizon_hours=48
        )
        h_feat = _add_synoptic_and_calendar_features(
            w_df.drop(columns=["u_wind", "v_wind"], errors="ignore").merge(traj_df, on="timestamp_utc", how="inner")
        )
        cwt_feats = self.cwt_grid.transform(traj_lats, traj_lons)
        h_feat = pd.concat([h_feat.reset_index(drop=True), cwt_feats.reset_index(drop=True)], axis=1)

        def _med(col: str, default: float) -> float:
            vals = [float(r[col]) for r in cleaned_city if r.get(col) is not None and np.isfinite(float(r[col]))]
            return float(np.median(vals)) if vals else default

        pm10_vals = [float(r["pm10"]) for r in cleaned_city if r.get("pm10") is not None and np.isfinite(float(r["pm10"]))]
        h_feat["city_pm10_p20"] = float(np.percentile(pm10_vals, 20)) if pm10_vals else max(c_reg_obs * 1.4, 25.0)
        h_feat["city_pm10_med"] = float(np.median(pm10_vals)) if pm10_vals else max(c_reg_obs * 1.8, 35.0)
        h_feat["city_no2"] = _med("no2", 22.0)
        h_feat["city_so2"] = _med("so2", 8.0)
        h_feat["city_co"] = 0.7
        h_feat["city_o3"] = 28.0
        h_feat["reg_lag24"] = c_reg_obs
        h_feat["reg_lag48"] = c_reg_obs
        h_feat["reg_lag72"] = c_reg_obs
        h_feat["reg_roll7d_lag48"] = c_reg_obs

        last_x = h_feat.iloc[[-1]][REGIONAL_COLS].astype(np.float32)
        c_reg_ml = float(np.expm1(max(float(self.reg_xgb.predict(last_x)[0]), 0.0)))
        return float(np.clip(0.55 * c_reg_ml + 0.45 * c_reg_obs, 4.0, 220.0))

    def resolve_timestamp(self, timestamp_utc: str | None) -> pd.Timestamp:
        if not timestamp_utc:
            return pd.Timestamp(self.available_timestamps[-1])
        req = pd.to_datetime(timestamp_utc, utc=True)
        ts_arr = pd.DatetimeIndex(self.available_timestamps)
        idx = int(np.argmin(np.abs((ts_arr - req).total_seconds())))
        return pd.Timestamp(self.available_timestamps[idx])

    def build_surrogate_feature_row(
        self,
        lat: float,
        lon: float,
        meteo_row: pd.Series | dict[str, float],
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
            "temperature_2m": float(meteo_row.get("temperature_2m", 26.0)),
            "relative_humidity_2m": float(meteo_row.get("relative_humidity_2m", 60.0)),
            "precipitation": float(meteo_row.get("precipitation", 0.0)),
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


def build_sankey_graph(
    group_ug: dict[str, float],
    error_bands: dict[str, dict[str, float]],
    shap_drivers: dict[str, list[dict[str, Any]]],
    species_fracs: dict[str, tuple[float, float, float]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Construct clean 3-tier Sankey graph: Sources -> Pollutants -> Total AQI."""
    total_pm = max(sum(group_ug.values()), 1e-6)
    aqi, _ = compute_cpcb_pm25_aqi(total_pm)
    area_node = f"Total · AQI {aqi}"

    pollutant_totals: dict[str, float] = {p: 0.0 for p in POLLUTANT_NODES}
    links: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []

    ordered_groups = [
        "regional",
        *sorted((g for g in POLICY_GROUPS if g != "regional"), key=lambda g: float(group_ug.get(g, 0.0)), reverse=True),
    ]
    for grp in ordered_groups:
        val = max(0.0, float(group_ug.get(grp, 0.0)))
        if val < 0.25:
            continue
        # Bundle tiny sub-1.2% tail local sources into "Other Local" when major sources exist so labels never overlap
        tail_thresh = min(0.85, max(0.35, total_pm * 0.012))
        if grp != "regional" and total_pm > 20.0 and val < tail_thresh:
            other_band = error_bands[grp]
            f_fprm, f_pec, f_poa = species_fracs.get(grp, _NATIONAL_GROUP_FRACS[grp])
            for target, frac in (
                ("Primary Fine PM", f_fprm),
                ("Black Carbon (EC)", f_pec),
                ("Organic PM (POA)", f_poa),
            ):
                flow = val * frac
                if flow >= 0.02:
                    pollutant_totals[target] += flow
                    links.append(
                        {
                            "source": "Other Local",
                            "target": target,
                            "value": round(flow, 3),
                            "source_key": grp,
                            "plus_minus_pct": other_band["plus_minus_pct"],
                            "ci_low_ug": round(other_band["ci_low_ug"] * frac, 3),
                            "ci_high_ug": round(other_band["ci_high_ug"] * frac, 3),
                            "drivers": shap_drivers.get(grp, []),
                        }
                    )
            continue

        band = error_bands[grp]
        src_label = GROUP_DISPLAY_NAMES[grp]
        drivers = shap_drivers.get(grp, [])
        src_links: list[dict[str, Any]] = []

        if grp == "regional":
            target = "Secondary Aerosols"
            pollutant_totals[target] += val
            src_links.append(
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
            f_fprm, f_pec, f_poa = species_fracs.get(grp, _NATIONAL_GROUP_FRACS[grp])
            for target, frac in (
                ("Primary Fine PM", f_fprm),
                ("Black Carbon (EC)", f_pec),
                ("Organic PM (POA)", f_poa),
            ):
                flow = val * frac
                if flow < 0.02:
                    continue
                pollutant_totals[target] += flow
                src_links.append(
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

        if not src_links:
            continue
        links.extend(src_links)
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

    other_links = [lk for lk in links if lk["source"] == "Other Local"]
    if other_links:
        other_tot = sum(float(lk["value"]) for lk in other_links)
        nodes.append(
            {
                "name": "Other Local",
                "category": "source",
                "value": round(other_tot, 2),
                "plus_minus_pct": 80.0,
                "ci_low_ug": round(other_tot * 0.2, 2),
                "ci_high_ug": round(other_tot * 1.8, 2),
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


class AirshedEngine:
    """All-India multi-city coordinator with live poller, CAMS fusion, and click-anywhere MAP."""

    def __init__(self, default_city: str | None = None) -> None:
        self.default_city = get_airshed_config(default_city).city_name
        self._contexts: dict[str, CityContext] = {}
        self._ttl_cache = SQLiteTTLCache()
        self._cov_cache: OrderedDict[
            tuple[str, float, float, str],
            tuple[
                np.ndarray,
                np.ndarray,
                float,
                dict[str, float],
                dict[str, float],
                dict[str, list[dict[str, Any]]],
                dict[str, tuple[float, float, float]],
                str,
            ],
        ] = OrderedDict()
        self._india_ct_df: pd.DataFrame | None = None
        self._india_firms_df: pd.DataFrame | None = None
        self._india_ct_tree: cKDTree | None = None
        self._india_firms_tree: cKDTree | None = None
        self._india_firms_src_id: int = -1
        self._trained_cities_cache: list[str] = list_trained_cities()
        self._repair_cache: OrderedDict[tuple[Any, ...], tuple[list[dict[str, Any]], list[str]]] = OrderedDict()
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self.get_city_context(self.default_city)

    def get_city_context(self, city: str | None = None) -> CityContext:
        cfg = get_airshed_config(city or self.default_city)
        if cfg.ue_slug not in self._contexts:
            self._contexts[cfg.ue_slug] = CityContext(cfg.city_name)
        return self._contexts[cfg.ue_slug]

    def resolve_city_for_point(self, lat: float, lon: float) -> CityContext | None:
        """Auto-detect if (lat, lon) falls inside a trained high-res 0.01 deg airshed."""
        for city_name in self._trained_cities_cache:
            cfg = get_airshed_config(city_name)
            expanded = cfg.city_bbox.expand(0.06)
            if (
                expanded.min_lon <= lon <= expanded.max_lon
                and expanded.min_lat <= lat <= expanded.max_lat
            ):
                return self.get_city_context(city_name)
        return None

    async def preload_all_contexts(self) -> None:
        """Background startup warmup loading all trained CityContexts and India spatial indices."""
        try:
            self._get_india_tables()
            for city_name in self._trained_cities_cache:
                self.get_city_context(city_name)
                await asyncio.sleep(0)
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            logger.debug("Background context preload deferred: %s", exc)

    def _get_india_tables(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        if self._india_ct_df is None:
            pq_path = ROOT_DIR / "data" / "processed" / "india_point_sources.parquet"
            ct_path = ROOT_DIR / "data" / "raw" / "climate_trace" / "ind_pm2_5_source.csv"
            if pq_path.exists():
                self._india_ct_df = pd.read_parquet(pq_path)
            elif ct_path.exists():
                self._india_ct_df = load_climate_trace_sources(csv_path=ct_path, clip_to_city_ring=False)
                pq_path.parent.mkdir(parents=True, exist_ok=True)
                self._india_ct_df.to_parquet(pq_path, index=False)
            else:
                self._india_ct_df = pd.DataFrame()
            if not self._india_ct_df.empty:
                ct_coords = np.column_stack(
                    [
                        self._india_ct_df["latitude"].to_numpy(dtype=np.float64) * 111.32,
                        self._india_ct_df["longitude"].to_numpy(dtype=np.float64) * 100.0,
                    ]
                )
                self._india_ct_tree = cKDTree(ct_coords)

        cached_fires = self._ttl_cache.get("firms_recent:all_india")
        if cached_fires:
            sig = len(cached_fires) + hash(str(cached_fires[0].get("acq_date", "")))
            if self._india_firms_df is None or sig != self._india_firms_src_id:
                self._india_firms_df = filter_df_inside_india(pd.DataFrame(cached_fires)).reset_index(drop=True)
                self._india_firms_src_id = sig
                self._india_firms_tree = None
        elif self._india_firms_df is None:
            firms_dir = ROOT_DIR / "data" / "raw" / "firms_sat"
            if firms_dir.exists():
                f_df = load_firms_fires(firms_dir=firms_dir, clip_to_city_ring=False)
                self._india_firms_df = (
                    filter_df_inside_india(f_df).reset_index(drop=True) if not f_df.empty else pd.DataFrame()
                )
            else:
                self._india_firms_df = pd.DataFrame()

        if self._india_firms_df is not None and not self._india_firms_df.empty and self._india_firms_tree is None:
            f_coords = np.column_stack(
                [
                    self._india_firms_df["latitude"].to_numpy(dtype=np.float64) * 111.32,
                    self._india_firms_df["longitude"].to_numpy(dtype=np.float64) * 100.0,
                ]
            )
            self._india_firms_tree = cKDTree(f_coords)

        return self._india_ct_df, self._india_firms_df

    def _query_radius_km(self, df: pd.DataFrame, tree: cKDTree | None, lat: float, lon: float, radius_km: float = 95.0) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame()
        if tree is not None:
            cand_idx = tree.query_ball_point([lat * 111.32, lon * 100.0], r=radius_km * 1.18)
            if not cand_idx:
                return pd.DataFrame()
            sub = df.iloc[cand_idx].copy()
        else:
            sub = df.copy()
        dx, dy = latlon_to_local_km(
            sub["latitude"].to_numpy(dtype=np.float64),
            sub["longitude"].to_numpy(dtype=np.float64),
            ref_lat=lat,
            ref_lon=lon,
        )
        return sub[np.hypot(dx, dy) <= radius_km].copy()

    async def warmup_live_cycle(self) -> None:
        """Keep All-India CPCB, FIRMS, wind grid, CAMS AQ, and trained city meteo warm."""
        try:
            all_india = await asyncio.wait_for(
                fetch_live_cpcb_all_india(cache=self._ttl_cache, force_refresh=True),
                timeout=8.0,
            )
            logger.info("Live poller refreshed %d All-India CPCB stations", len(all_india))
        except (httpx.HTTPError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            logger.debug("Poller CPCB refresh deferred: %s", exc)

        try:
            await asyncio.wait_for(
                fetch_india_wind_and_cams_grid(cache=self._ttl_cache, force_refresh=True),
                timeout=8.0,
            )
        except (httpx.HTTPError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            logger.debug("Poller India env grid deferred: %s", exc)

        try:
            await asyncio.wait_for(
                fetch_firms_recent(clip_to_city_ring=False, cache=self._ttl_cache, force_refresh=True),
                timeout=6.0,
            )
        except (httpx.HTTPError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            logger.debug("Poller FIRMS refresh deferred: %s", exc)

        for city_name in self._trained_cities_cache:
            cfg = get_airshed_config(city_name)
            try:
                await asyncio.wait_for(
                    asyncio.gather(
                        fetch_openmeteo_spatial_grid(cfg.center_lat, cfg.center_lon, cache=self._ttl_cache),
                        fetch_openmeteo_past_winds(cfg.center_lat, cfg.center_lon, past_days=2, cache=self._ttl_cache),
                        fetch_openmeteo_air_quality(cfg.center_lat, cfg.center_lon, past_days=2, cache=self._ttl_cache),
                    ),
                    timeout=7.0,
                )
                await self.attribute(cfg.center_lat, cfg.center_lon, city=cfg.city_name, mode="live")
            except (httpx.HTTPError, TimeoutError, json.JSONDecodeError, OSError) as exc:
                logger.debug("Poller city meteo warmup skipped for %s: %s", city_name, exc)

    def _put_cov_cache(
        self,
        scope_slug: str,
        lat: float,
        lon: float,
        ts_key: str,
        cov_alpha: np.ndarray,
        d_query_12: np.ndarray,
        c_reg_prior: float,
        meteo_dict: dict[str, float],
        group_ug: dict[str, float],
        shap_drivers: dict[str, list[dict[str, Any]]],
        species_fracs: dict[str, tuple[float, float, float]],
        city_label: str,
    ) -> None:
        for key_ts in (ts_key, "__latest__"):
            key = (scope_slug, round(lat, 4), round(lon, 4), key_ts)
            self._cov_cache[key] = (
                cov_alpha,
                d_query_12,
                float(c_reg_prior),
                meteo_dict,
                dict(group_ug),
                shap_drivers,
                species_fracs,
                city_label,
            )
            self._cov_cache.move_to_end(key)
        while len(self._cov_cache) > 256:
            self._cov_cache.popitem(last=False)

    def _get_cov_cache(
        self,
        lat: float,
        lon: float,
        ts_key: str,
        scope_slug: str | None = None,
    ):
        scopes = [scope_slug] if scope_slug else ["national", *(c.ue_slug for c in CITY_REGISTRY.values())]
        for sc in scopes:
            if not sc:
                continue
            for kt in (ts_key, "__latest__"):
                val = self._cov_cache.get((sc, round(lat, 4), round(lon, 4), kt))
                if val is not None:
                    return val
        return None

    def _apply_history_snapshot(
        self,
        raw_rows: list[dict[str, Any]],
        target_ts: pd.Timestamp,
        scale_fallback: float = 1.0,
        tol_minutes: int = 90,
    ) -> list[dict[str, Any]]:
        """Substitute real logged SQLite CPCB readings near target_ts, scaling missing stations smoothly."""
        if not raw_rows:
            return []
        snap = self._ttl_cache.get_history_snapshot(target_ts.to_pydatetime(), tolerance_minutes=tol_minutes)
        out: list[dict[str, Any]] = []
        for r in raw_rows:
            item = dict(r)
            key = str(item.get("station_id") or item.get("station_name") or "").strip()
            rec = snap.get(key)
            if rec is not None and rec.get("pm2_5") is not None:
                item["pm2_5"] = rec["pm2_5"]
                if rec.get("pm10") is not None:
                    item["pm10"] = rec["pm10"]
                if rec.get("no2") is not None:
                    item["no2"] = rec["no2"]
                if rec.get("so2") is not None:
                    item["so2"] = rec["so2"]
                if rec.get("timestamp_utc"):
                    item["timestamp_utc"] = rec["timestamp_utc"]
            elif abs(scale_fallback - 1.0) > 1e-4 and item.get("pm2_5") is not None:
                item["pm2_5"] = round(float(item["pm2_5"]) * scale_fallback, 2)
            out.append(item)
        return out

    def _detect_and_repair_stations(
        self,
        raw_rows: list[dict[str, Any]],
        ctx: CityContext | None = None,
        past_winds: list[dict[str, Any]] | None = None,
        target_ts: pd.Timestamp | None = None,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Detect live sensor dropouts/flatlines/spikes and repair via Stage 1 DAE or spatial IDW."""
        if not raw_rows:
            return [], []

        rep_key: tuple[Any, ...] | None = None
        if ctx is None and len(raw_rows) >= 50:
            rep_key = (
                len(raw_rows),
                str(raw_rows[0].get("timestamp_utc")),
                str(raw_rows[-1].get("pm2_5")),
                int(sum(1 for r in raw_rows if r.get("pm2_5") is not None)),
            )
            cached_rep = self._repair_cache.get(rep_key)
            if cached_rep is not None:
                self._repair_cache.move_to_end(rep_key)
                return cached_rep

        keys = [str(r.get("station_id") or r.get("station_name") or "") for r in raw_rows]
        hist_df = self._ttl_cache.get_recent_station_history(keys, hours=24)
        stuck_keys: set[str] = set()
        if not hist_df.empty:
            for st_k, grp in hist_df.groupby("station_key"):
                vals = pd.to_numeric(grp["pm2_5"], errors="coerce").to_numpy(dtype=np.float64)
                if len(vals) >= 6 and np.any(detect_physical_faults(vals)[-2:]):
                    stuck_keys.add(str(st_k))

        dae_repairs = (
            ctx.repair_live_stations_with_dae(raw_rows, hist_df, past_winds or [], target_ts)
            if (ctx is not None and target_ts is not None)
            else None
        )

        lats = np.array([float(r["latitude"]) for r in raw_rows], dtype=np.float64)
        lons = np.array([float(r["longitude"]) for r in raw_rows], dtype=np.float64)
        vals = np.array(
            [
                float(r["pm2_5"]) if r.get("pm2_5") is not None else np.nan
                for r in raw_rows
            ],
            dtype=np.float64,
        )
        valid_mask = np.isfinite(vals) & (vals >= 1.5) & (vals <= 900.0)
        for i, k in enumerate(keys):
            if k in stuck_keys:
                valid_mask[i] = False

        repaired_ids: list[str] = []
        cleaned_rows: list[dict[str, Any]] = []
        ref_lat = float(np.mean(lats))
        ref_lon = float(np.mean(lons))
        x_km, y_km = latlon_to_local_km(lats, lons, ref_lat=ref_lat, ref_lon=ref_lon)

        valid_idx = np.where(valid_mask)[0]
        if len(valid_idx) == 0 and not dae_repairs:
            return [], []

        for i, row in enumerate(raw_rows):
            if len(valid_idx) > 0:
                d2 = (x_km[valid_idx] - x_km[i]) ** 2 + (y_km[valid_idx] - y_km[i]) ** 2
                local_vals = vals[valid_idx]
                near = d2 <= 45.0**2
                local_med = float(np.median(local_vals[near])) if np.any(near) else float(np.median(local_vals))
                is_spike = bool(valid_mask[i] and vals[i] > max(140.0, local_med * 3.5))
            else:
                d2 = np.array([], dtype=np.float64)
                local_vals = np.array([], dtype=np.float64)
                is_spike = False

            needs_fix = (not valid_mask[i]) or is_spike
            dae_entry = dae_repairs.get(keys[i]) if dae_repairs else None

            if dae_entry is not None and (needs_fix or dae_entry[1]):
                pm_val = dae_entry[0]
                needs_fix = True
            elif needs_fix and len(valid_idx) > 0:
                weights = 1.0 / np.maximum(d2, 0.5)
                pm_val = float(np.sum(weights * local_vals) / np.sum(weights))
            elif valid_mask[i]:
                pm_val = float(vals[i])
            else:
                pm_val = 35.0
                needs_fix = True

            if needs_fix:
                repaired_ids.append(keys[i])

            item = dict(row)
            item["pm2_5_repaired"] = round(pm_val, 2)
            item["status"] = "repaired" if needs_fix else "live"
            cleaned_rows.append(item)

        if rep_key is not None:
            self._repair_cache[rep_key] = (cleaned_rows, repaired_ids)
            while len(self._repair_cache) > 8:
                self._repair_cache.popitem(last=False)

        return cleaned_rows, repaired_ids

    def _build_live_window_df(
        self,
        raw_sub: list[dict[str, Any]],
        cleaned_target: list[dict[str, Any]],
        past_winds: list[dict[str, Any]],
        w_idx: int,
        cams_aq: list[dict[str, Any]],
        c_reg_target: float,
        default_no2: float,
        default_so2: float,
        target_ts: pd.Timestamp,
    ) -> pd.DataFrame:
        """Assemble trailing multi-hour (up to 6 strided frames) window for Stage 3 Bayesian MAP."""
        if not past_winds or not cleaned_target:
            return pd.DataFrame(
                [
                    {
                        "timestamp_utc": target_ts,
                        "station_id": str(r.get("station_id") or r.get("station_name")),
                        "latitude": float(r["latitude"]),
                        "longitude": float(r["longitude"]),
                        "u_wind": float(past_winds[w_idx]["u_wind"]) if past_winds else 1.5,
                        "v_wind": float(past_winds[w_idx]["v_wind"]) if past_winds else -0.8,
                        "pblh_filled": float(past_winds[w_idx]["pblh_m"]) if past_winds else 520.0,
                        "pm2_5_cleaned": float(r["pm2_5_repaired"]),
                        "c_regional_pred": c_reg_target,
                        "no2": r.get("no2") if r.get("no2") is not None else default_no2,
                        "so2": r.get("so2") if r.get("so2") is not None else default_so2,
                    }
                    for r in cleaned_target
                ]
            )

        base_cams_pm = (
            max(float(cams_aq[min(w_idx, len(cams_aq) - 1)]["pm2_5"]), 5.0)
            if cams_aq
            else 25.0
        )
        frame_indices = sorted({max(0, w_idx - off) for off in (10, 8, 6, 4, 2, 0)})
        rows: list[dict[str, Any]] = []
        for k_idx in frame_indices:
            w_k = past_winds[k_idx]
            f_ts = pd.to_datetime(w_k["timestamp_utc"], utc=True)
            if k_idx == w_idx:
                frame_cleaned = cleaned_target
                c_reg_f = c_reg_target
            else:
                cams_scale = 1.0
                if cams_aq and k_idx < len(cams_aq):
                    cams_scale = float(np.clip(float(cams_aq[k_idx]["pm2_5"]) / base_cams_pm, 0.55, 1.75))
                snap_rows = self._apply_history_snapshot(raw_sub, f_ts, scale_fallback=cams_scale)
                frame_cleaned, _ = self._detect_and_repair_stations(snap_rows)
                c_reg_f = float(np.clip(c_reg_target * (0.3 + 0.7 * cams_scale), 4.0, 220.0))

            u_f = float(w_k["u_wind"])
            v_f = float(w_k["v_wind"])
            pb_f = float(w_k["pblh_m"])
            pr_f = float(w_k.get("precipitation", 0.0))
            default_co = float(cams_aq[k_idx].get("co", 0.6)) if (cams_aq and k_idx < len(cams_aq)) else 0.6
            for r in frame_cleaned:
                rows.append(
                    {
                        "timestamp_utc": f_ts,
                        "station_id": str(r.get("station_id") or r.get("station_name")),
                        "latitude": float(r["latitude"]),
                        "longitude": float(r["longitude"]),
                        "u_wind": u_f,
                        "v_wind": v_f,
                        "pblh_filled": pb_f,
                        "precipitation": pr_f,
                        "pm2_5_cleaned": float(r["pm2_5_repaired"]),
                        "pm10": r.get("pm10"),
                        "c_regional_pred": c_reg_f,
                        "no2": r.get("no2") if r.get("no2") is not None else default_no2,
                        "so2": r.get("so2") if r.get("so2") is not None else default_so2,
                        "co": r.get("co") if r.get("co") is not None else default_co,
                    }
                )
        return pd.DataFrame(rows)

    async def _acquire_all_india_stations(self, mode: str) -> list[dict[str, Any]]:
        cached = self._ttl_cache.get(CPCB_ALL_INDIA_CACHE_KEY)
        if cached is not None:
            return cached
        if mode == "auto":
            snaps = _parse_local_cpcb_snapshot()
            if snaps:
                self._ttl_cache.set(CPCB_ALL_INDIA_CACHE_KEY, snaps)
            return snaps
        try:
            return await asyncio.wait_for(
                fetch_live_cpcb_all_india(cache=self._ttl_cache), timeout=6.0
            )
        except (httpx.HTTPError, TimeoutError, json.JSONDecodeError, OSError):
            snaps = _parse_local_cpcb_snapshot()
            if snaps:
                self._ttl_cache.set(CPCB_ALL_INDIA_CACHE_KEY, snaps)
            return snaps

    def _interp_env_from_grid(
        self, lat: float, lon: float
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Instantaneous bilinear interpolation from cached India env grid (zero HTTP latency)."""
        env = self._ttl_cache.get(INDIA_ENV_GRID_CACHE_KEY) or self._ttl_cache.get("india_env_grid:6x6")
        if not env:
            return [], []
        wg = env.get("wind_grid") or {}
        lats = wg.get("lats") or []
        lons = wg.get("lons") or []
        frames = env.get("history") or []
        if not lats or not lons or not frames:
            return [], []

        ny, nx = len(lats), len(lons)
        fy = float(np.clip(((lat - lats[0]) / max(lats[-1] - lats[0], 1e-6)) * (ny - 1), 0.0, ny - 1))
        fx = float(np.clip(((lon - lons[0]) / max(lons[-1] - lons[0], 1e-6)) * (nx - 1), 0.0, nx - 1))
        y0, x0 = math.floor(fy), math.floor(fx)
        y1, x1 = min(ny - 1, y0 + 1), min(nx - 1, x0 + 1)
        dy, dx = fy - y0, fx - x0

        def _bi(arr: list[float] | None, default: float) -> float:
            if not arr or len(arr) < ny * nx:
                return default
            return float(
                arr[y0 * nx + x0] * (1 - dx) * (1 - dy)
                + arr[y0 * nx + x1] * dx * (1 - dy)
                + arr[y1 * nx + x0] * (1 - dx) * dy
                + arr[y1 * nx + x1] * dx * dy
            )

        winds_out: list[dict[str, Any]] = []
        aq_out: list[dict[str, Any]] = []
        for fr in frames:
            ts = str(fr.get("timestamp_utc") or "")
            u_v = _bi(fr.get("u"), 1.5)
            v_v = _bi(fr.get("v"), -0.8)
            winds_out.append(
                {
                    "timestamp_utc": ts,
                    "u_wind": u_v,
                    "v_wind": v_v,
                    "wind_speed_10m": math.hypot(u_v, v_v),
                    "pblh_m": _bi(fr.get("pblh_m"), 520.0),
                    "temperature_2m": 26.0,
                    "relative_humidity_2m": 60.0,
                    "precipitation": _bi(fr.get("precipitation"), 0.0),
                }
            )
            aq_out.append(
                {
                    "timestamp_utc": ts,
                    "pm2_5": _bi(fr.get("pm2_5"), 32.0),
                    "pm10": _bi(fr.get("pm10"), 64.0),
                    "dust": _bi(fr.get("dust"), 7.0),
                    "no2": _bi(fr.get("no2"), 16.0),
                    "so2": _bi(fr.get("so2"), 7.0),
                    "o3": _bi(fr.get("o3"), 38.0),
                    "co": _bi(fr.get("co"), 0.65),
                }
            )
        return winds_out, aq_out

    def _lookup_cached_point_env(
        self, lat: float, lon: float
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
        """Return (winds, aq, from_point_cache) from quantized cache or interpolated grid."""
        q_w_lat, q_w_lon = round(float(lat), 1), round(float(lon), 1)
        q_aq_lat, q_aq_lon = round(float(lat) * 4.0) / 4.0, round(float(lon) * 4.0) / 4.0
        for days_try in (2, 1):
            for w_k, aq_k in (
                (f"openmeteo_past_winds:{q_w_lat:.1f}:{q_w_lon:.1f}:{days_try}", f"openmeteo_aq:{q_aq_lat:.2f}:{q_aq_lon:.2f}:{days_try}"),
                (f"openmeteo_past_winds:{lat:.2f}:{lon:.2f}:{days_try}", f"openmeteo_aq:{lat:.2f}:{lon:.2f}:{days_try}"),
            ):
                cached_w = self._ttl_cache.get(w_k)
                cached_aq = self._ttl_cache.get(aq_k)
                if cached_w is not None and cached_aq is not None:
                    return cached_w, cached_aq, True
        grid_w, grid_aq = self._interp_env_from_grid(lat, lon)
        if grid_w and grid_aq:
            return grid_w, grid_aq, False
        return [], [], False

    async def _acquire_point_env(
        self, lat: float, lon: float, mode: str
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        cached_w, cached_aq, exact_hit = self._lookup_cached_point_env(lat, lon)
        if exact_hit:
            return cached_w, cached_aq
        if cached_w and cached_aq:
            # Fast stale-while-revalidate: serve grid-interpolated env immediately and refine asynchronously.
            if mode == "live" and os.getenv("AIRSHED_DISABLE_POLLER") != "1":
                async def _bg_fetch() -> None:
                    try:
                        await asyncio.gather(
                            fetch_openmeteo_past_winds(lat, lon, past_days=2, cache=self._ttl_cache),
                            fetch_openmeteo_air_quality(lat, lon, past_days=2, cache=self._ttl_cache),
                        )
                    except (httpx.HTTPError, TimeoutError, OSError):
                        pass

                task = asyncio.create_task(_bg_fetch())
                self._bg_tasks.add(task)
                task.add_done_callback(self._bg_tasks.discard)
            return cached_w, cached_aq

        if mode == "auto":
            return [], []
        try:
            w_res, aq_res = await asyncio.wait_for(
                asyncio.gather(
                    fetch_openmeteo_past_winds(lat, lon, past_days=2, cache=self._ttl_cache),
                    fetch_openmeteo_air_quality(lat, lon, past_days=2, cache=self._ttl_cache),
                ),
                timeout=6.0,
            )
            return w_res, aq_res
        except (httpx.HTTPError, TimeoutError, json.JSONDecodeError, OSError):
            cw, ca, _ = self._lookup_cached_point_env(lat, lon)
            return cw, ca

    def _attribute_from_city_window(
        self,
        ctx: CityContext,
        lat: float,
        lon: float,
        win_df: pd.DataFrame,
        meteo_row: dict[str, float] | pd.Series,
        target_ts: pd.Timestamp,
        wind_history_uv: list[tuple[float, float]] | None,
        data_mode: str,
        hours_ago: int,
        repaired_count: int,
        t0: float,
    ) -> dict[str, Any]:
        u_ms = float(meteo_row["u_wind"])
        v_ms = float(meteo_row["v_wind"])
        pblh_m = float(meteo_row["pblh_filled"])
        wind_spd = float(meteo_row["wind_speed_10m"])
        precip_mm_h = float(meteo_row.get("precipitation", 0.0))
        wind_dir = float((math.degrees(math.atan2(-u_ms, -v_ms)) + 360.0) % 360.0)
        c_reg_prior = float(meteo_row["c_regional_pred"])

        stage3_res = ctx.assimilator.attribute_point(
            lat=lat,
            lon=lon,
            window_station_records=win_df,
            query_u_ms=u_ms,
            query_v_ms=v_ms,
            query_pblh_m=pblh_m,
            query_timestamp_utc=target_ts,
            query_c_regional_prior=c_reg_prior,
            wind_history_uv=wind_history_uv,
            query_precip_mm_h=precip_mm_h,
        )

        group_ug: dict[str, float] = {g: 0.0 for g in POLICY_GROUPS}
        for sec, val in zip(SECTORS, stage3_res.sector_ug_m3):
            group_ug[UE_SECTOR_TO_GROUP[sec]] += float(val)
        group_ug["regional"] = float(stage3_res.regional_ug_m3)

        feat_row = ctx.build_surrogate_feature_row(lat, lon, meteo_row, target_ts)
        shap_drivers: dict[str, list[dict[str, Any]]] = {}
        if ctx.shap_explainer is not None:
            shap_drivers, _ = ctx.shap_explainer.explain_point(feat_row, top_k=3)

        d_query_12 = (
            stage3_res.sector_d_12
            if stage3_res.sector_d_12 is not None
            else ctx.dispersion.transfer_matrix(
                [lat],
                [lon],
                u_ms=u_ms,
                v_ms=v_ms,
                pblh_m=pblh_m,
                timestamp_utc=target_ts,
                precip_mm_h=precip_mm_h,
                target_ts_utc=target_ts,
            )[0]
        )
        meteo_dict = {
            "u_wind": u_ms,
            "v_wind": v_ms,
            "wind_speed_10m": wind_spd,
            "pblh_filled": pblh_m,
            "temperature_2m": float(meteo_row.get("temperature_2m", 26.0)),
            "relative_humidity_2m": float(meteo_row.get("relative_humidity_2m", 60.0)),
            "precipitation": precip_mm_h,
            "c_regional_pred": c_reg_prior,
        }
        self._put_cov_cache(
            ctx.cfg.ue_slug,
            lat,
            lon,
            target_ts.isoformat(),
            stage3_res.cov_alpha,
            d_query_12,
            c_reg_prior,
            meteo_dict,
            group_ug,
            shap_drivers,
            ctx.group_species_fracs,
            ctx.cfg.city_name,
        )

        error_bands = compute_sankey_error_bands(
            group_ug,
            cov_alpha=stage3_res.cov_alpha,
            sector_d_12=d_query_12,
            c_regional_prior=c_reg_prior,
            krige_std_ug=stage3_res.krige_std_ug,
            regime=_infer_regime(target_ts, precip_mm_h, pblh_m),
        )
        sankey_nodes, sankey_links = build_sankey_graph(
            group_ug, error_bands, shap_drivers, ctx.group_species_fracs
        )

        total_ug = float(sum(group_ug.values()))
        reg_ug = float(group_ug["regional"])
        local_ug = max(0.0, total_ug - reg_ug)
        aqi, aqi_cat = compute_cpcb_pm25_aqi(total_ug)
        nearest = ctx.spatial_idx.nearest_cell(lat, lon)
        shares_pct = {
            g: round(100.0 * group_ug[g] / max(total_ug, 1e-6), 2) for g in POLICY_GROUPS
        }
        adv_summary, adv_action = _AQI_ADVISORIES.get(aqi_cat, _AQI_ADVISORIES["Moderate"])
        culprits = _extract_upwind_culprits(
            lat,
            lon,
            stage3_res.upwind_plume_geojson,
            ctx.point_sources_df,
            ctx.firms_df,
            target_ts=target_ts,
        )

        # Ambient multi-pollutant summary near receptor (cleanly separated from PM2.5 Sankey)
        cur_slice = win_df[win_df["timestamp_utc"] == target_ts]
        if cur_slice.empty:
            cur_slice = win_df

        def _ambient_med(col: str, nd: int = 1) -> float | None:
            if col not in cur_slice.columns:
                return None
            val = float(pd.to_numeric(cur_slice[col], errors="coerce").median())
            return round(val, nd) if np.isfinite(val) else None

        ambient_readings = {
            "pm2_5": round(total_ug, 1),
            "pm10": _ambient_med("pm10", 1),
            "no2": _ambient_med("no2", 1),
            "so2": _ambient_med("so2", 1),
            "o3": _ambient_med("o3", 1),
            "co": _ambient_med("co", 2),
        }

        return {
            "city": ctx.cfg.city_name,
            "resolution_tier": "airshed_0.01deg",
            "driver_mode": "tree_shap",
            "hours_ago": hours_ago,
            "timestamp_utc": target_ts.isoformat(),
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "nearest_grid_id": str(nearest["grid_id"]),
            "data_mode": data_mode,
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
            "repaired_stations_count": repaired_count,
            "ambient_readings": ambient_readings,
            "advisory": {"health_impact": adv_summary, "recommended_action": adv_action},
            "upwind_culprits": culprits,
            "sector_shares_ug": {k: round(v, 3) for k, v in group_ug.items()},
            "sector_shares_pct": shares_pct,
            "error_bands": error_bands,
            "shap_drivers": shap_drivers,
            "sankey_nodes": sankey_nodes,
            "sankey_links": sankey_links,
            "upwind_plume_geojson": stage3_res.upwind_plume_geojson,
        }

    def _attribute_national(
        self,
        lat: float,
        lon: float,
        all_india: list[dict[str, Any]],
        past_winds: list[dict[str, Any]],
        cams_aq: list[dict[str, Any]],
        hours_ago: int,
        mode_used: str,
        t0: float,
    ) -> dict[str, Any]:
        """Run universal live Gaussian + Bayesian MAP attribution anywhere inside India."""
        ct_df, firms_df = self._get_india_tables()
        in_pts = self._query_radius_km(ct_df, self._india_ct_tree, lat, lon, 95.0)
        in_fires = self._query_radius_km(firms_df, self._india_firms_tree, lat, lon, 95.0)

        # Select meteorological & CAMS AQ frame matching hours_ago
        if past_winds:
            w_idx = max(0, len(past_winds) - 1 - hours_ago)
            w_cur = past_winds[w_idx]
            u_ms = float(w_cur["u_wind"])
            v_ms = float(w_cur["v_wind"])
            wind_spd = float(w_cur["wind_speed_10m"])
            pblh_m = float(w_cur["pblh_m"])
            precip_mm_h = float(w_cur.get("precipitation", 0.0))
            target_ts = pd.to_datetime(w_cur["timestamp_utc"], utc=True)
            h_slice = past_winds[max(0, w_idx - 11) : w_idx + 1]
            wind_history_uv = [(float(r["u_wind"]), float(r["v_wind"])) for r in h_slice]
        else:
            w_idx = 0
            u_ms, v_ms, wind_spd, pblh_m, precip_mm_h = 1.6, -0.9, 1.84, 520.0, 0.0
            target_ts = pd.Timestamp.now(UTC).floor("h") - pd.Timedelta(hours=hours_ago)
            wind_history_uv = None

        if cams_aq:
            aq_idx = max(0, len(cams_aq) - 1 - hours_ago)
            aq_now = cams_aq[aq_idx]
            aq_latest = cams_aq[-1]
            cams_pm = float(aq_now["pm2_5"])
            cams_dust = float(aq_now["dust"])
            cams_no2 = float(aq_now["no2"])
            cams_so2 = float(aq_now["so2"])
            diurnal_scale = float(np.clip(cams_pm / max(float(aq_latest["pm2_5"]), 5.0), 0.55, 1.75)) if hours_ago > 0 else 1.0
        else:
            cams_pm, cams_dust, cams_no2, cams_so2, diurnal_scale = 38.0, 8.0, 18.0, 8.0, 1.0

        # Pick nearest CPCB stations within 220 km (minimum 4 nearest across India)
        dx_s, dy_s = latlon_to_local_km(
            np.array([float(r["latitude"]) for r in all_india], dtype=np.float64),
            np.array([float(r["longitude"]) for r in all_india], dtype=np.float64),
            ref_lat=lat,
            ref_lon=lon,
        )
        dist_s = np.hypot(dx_s, dy_s)
        order_s = np.argsort(dist_s)
        near_sorted = order_s[dist_s[order_s] <= 220.0]
        pick_idx = order_s[: min(6, len(all_india))] if len(near_sorted) < 4 else near_sorted[:28]

        raw_sub = [all_india[int(i)] for i in pick_idx]
        target_raw_sub = (
            self._apply_history_snapshot(raw_sub, target_ts, scale_fallback=diurnal_scale)
            if hours_ago > 0
            else raw_sub
        )
        cleaned_sub, repaired_ids = self._detect_and_repair_stations(target_raw_sub)

        closest_station = raw_sub[0] if raw_sub else {}
        nearest_city = str(closest_station.get("city") or closest_station.get("state") or "India").strip()
        nearest_dist = float(dist_s[pick_idx[0]]) if len(pick_idx) > 0 else 0.0
        location_label = nearest_city if nearest_dist <= 35.0 else f"India ({nearest_city} {nearest_dist:.0f}km)"
        for cfg in CITY_REGISTRY.values():
            if math.hypot(lat - cfg.center_lat, lon - cfg.center_lon) <= 0.35:
                location_label = cfg.city_name
                break

        # Build CAMS-informed synthetic urban grid + auto-calibrate to local station excess
        pm_obs_list = [float(r["pm2_5_repaired"]) for r in cleaned_sub]
        med_obs = float(np.median(pm_obs_list)) if pm_obs_list else cams_pm
        q20_obs = float(np.percentile(pm_obs_list, 20)) if pm_obs_list else cams_pm * 0.7
        reg_raw = (
            min(0.66 * q20_obs, max(0.62 * cams_pm, 15.0))
            if med_obs > 90.0
            else 0.72 * min(q20_obs, max(cams_pm, 10.0))
        )
        c_reg_prior = float(np.clip(reg_raw, 5.0, 220.0))
        delta_loc_target = max(med_obs - c_reg_prior, 8.0)

        km_lat = 1.0 / 111.32
        km_lon = 1.0 / max(111.32 * math.cos(math.radians(lat)), 1e-6)
        grid_rows: list[dict[str, Any]] = []
        sector_tpy_map = {
            "road": max(2400.0, cams_no2 * 140.0),
            "dust": max(2000.0, cams_dust * 180.0),
            "cook": max(1100.0, med_obs * 24.0),
            "waste": 950.0,
            "dgset": 700.0,
            "indlight": max(900.0, cams_so2 * 95.0),
            "bricks": 850.0,
        }
        offsets = (-12.0, -4.0, 4.0, 12.0)
        for ox in offsets:
            for oy in offsets:
                dist_decay = math.exp(-(ox * ox + oy * oy) / (2.0 * 11.0**2))
                for sec, base_tpy in sector_tpy_map.items():
                    grid_rows.append(
                        {
                            "grid_id": f"nat_{ox}_{oy}",
                            "ix": 1,
                            "iy": 1,
                            "midlong": lon + ox * km_lon,
                            "midlat": lat + oy * km_lat,
                            "sector": sec,
                            "pm2_5_ug_s": (base_tpy * dist_decay / 16.0) * TONS_PER_YEAR_TO_UG_PER_S,
                        }
                    )
        local_grid = pd.DataFrame(grid_rows)
        nat_disp = VectorizedDispersionModel(
            grid_df=local_grid,
            point_sources_df=in_pts,
            firms_df=in_fires,
            kernel_calibration=1.0,
        )
        if cleaned_sub:
            d_probe = nat_disp.transfer_matrix(
                [float(r["latitude"]) for r in cleaned_sub],
                [float(r["longitude"]) for r in cleaned_sub],
                u_ms=u_ms,
                v_ms=v_ms,
                pblh_m=pblh_m,
                timestamp_utc=target_ts,
            )
            mean_d_loc = max(float(np.mean(d_probe.sum(axis=1))), 1e-4)
            nat_disp.kernel_calibration = float(np.clip(delta_loc_target / mean_d_loc, 0.25, 35.0))
        nat_assimilator = BayesianMAPAssimilator(nat_disp, sigma_obs=max(4.5, 0.08 * med_obs))

        win_df = self._build_live_window_df(
            raw_sub=raw_sub,
            cleaned_target=cleaned_sub,
            past_winds=past_winds,
            w_idx=w_idx,
            cams_aq=cams_aq,
            c_reg_target=c_reg_prior,
            default_no2=cams_no2,
            default_so2=cams_so2,
            target_ts=target_ts,
        )

        res = nat_assimilator.attribute_point(
            lat=lat,
            lon=lon,
            window_station_records=win_df,
            query_u_ms=u_ms,
            query_v_ms=v_ms,
            query_pblh_m=pblh_m,
            query_timestamp_utc=target_ts,
            query_c_regional_prior=c_reg_prior,
            wind_history_uv=wind_history_uv,
            query_precip_mm_h=precip_mm_h,
        )

        group_ug: dict[str, float] = {g: 0.0 for g in POLICY_GROUPS}
        for sec, val in zip(SECTORS, res.sector_ug_m3):
            group_ug[UE_SECTOR_TO_GROUP[sec]] += float(val)
        group_ug["regional"] = float(res.regional_ug_m3)

        # Build crisp physical drivers from CAMS + meteorology for national queries
        shap_drivers: dict[str, list[dict[str, Any]]] = {}
        base_drivers = [
            {
                "feature": "pblh_filled",
                "label": "Mixing height (PBLH)",
                "shap_value": round((500.0 - pblh_m) / 120.0, 2),
                "feature_value": round(pblh_m, 1),
                "direction": "up" if pblh_m < 500.0 else "down",
                "explanation": f"Mixing height ({pblh_m:.0f} m) {'traps' if pblh_m < 500.0 else 'disperses'} surface plumes",
            },
            {
                "feature": "wind_speed_10m",
                "label": "Wind speed",
                "shap_value": round((2.5 - wind_spd) * 1.4, 2),
                "feature_value": round(wind_spd, 1),
                "direction": "up" if wind_spd < 2.5 else "down",
                "explanation": f"Wind ({wind_spd:.1f} m/s) {'stagnates' if wind_spd < 2.5 else 'flushes'} upwind plumes",
            },
            {
                "feature": "c_regional_pred",
                "label": "CAMS background & NO2",
                "shap_value": round(cams_no2 * 0.12, 2),
                "feature_value": round(cams_no2, 1),
                "direction": "up",
                "explanation": f"CAMS tracer signals (NO2 {cams_no2:.0f}, Dust {cams_dust:.0f} µg/m³)",
            },
        ]
        for grp in POLICY_GROUPS:
            shap_drivers[grp] = base_drivers

        d_query_12 = (
            res.sector_d_12
            if res.sector_d_12 is not None
            else nat_disp.transfer_matrix(
                [lat],
                [lon],
                u_ms=u_ms,
                v_ms=v_ms,
                pblh_m=pblh_m,
                timestamp_utc=target_ts,
                precip_mm_h=precip_mm_h,
                target_ts_utc=target_ts,
            )[0]
        )
        meteo_dict = {
            "u_wind": u_ms,
            "v_wind": v_ms,
            "wind_speed_10m": wind_spd,
            "pblh_filled": pblh_m,
            "temperature_2m": 26.0,
            "relative_humidity_2m": 60.0,
            "precipitation": precip_mm_h,
            "c_regional_pred": c_reg_prior,
        }
        self._put_cov_cache(
            "national",
            lat,
            lon,
            target_ts.isoformat(),
            res.cov_alpha,
            d_query_12,
            c_reg_prior,
            meteo_dict,
            group_ug,
            shap_drivers,
            _NATIONAL_GROUP_FRACS,
            location_label,
        )

        error_bands = compute_sankey_error_bands(
            group_ug,
            cov_alpha=res.cov_alpha,
            sector_d_12=d_query_12,
            c_regional_prior=c_reg_prior,
            krige_std_ug=res.krige_std_ug,
            regime=_infer_regime(target_ts, precip_mm_h, pblh_m),
        )
        sankey_nodes, sankey_links = build_sankey_graph(
            group_ug, error_bands, shap_drivers, _NATIONAL_GROUP_FRACS
        )
        total_ug = float(sum(group_ug.values()))
        reg_ug = float(group_ug["regional"])
        local_ug = max(0.0, total_ug - reg_ug)
        aqi, aqi_cat = compute_cpcb_pm25_aqi(total_ug)
        adv_summary, adv_action = _AQI_ADVISORIES.get(aqi_cat, _AQI_ADVISORIES["Moderate"])
        culprits = _extract_upwind_culprits(
            lat, lon, res.upwind_plume_geojson, in_pts, in_fires, target_ts=target_ts
        )
        wind_dir = float((math.degrees(math.atan2(-u_ms, -v_ms)) + 360.0) % 360.0)
        near_sub = [cleaned_sub[j] for j in range(min(5, len(cleaned_sub)))]
        aq_now_row = cams_aq[min(w_idx, len(cams_aq) - 1)] if cams_aq else {}

        def _nat_ambient(st_key: str, aq_key: str, fallback: float | None, nd: int = 1) -> float | None:
            vals = [float(r[st_key]) for r in near_sub if r.get(st_key) is not None and np.isfinite(float(r[st_key]))]
            if vals:
                return round(float(np.median(vals)), nd)
            if aq_key in aq_now_row and aq_now_row[aq_key] is not None:
                return round(float(aq_now_row[aq_key]), nd)
            return fallback

        ambient_readings = {
            "pm2_5": round(total_ug, 1),
            "pm10": _nat_ambient("pm10", "pm10", None, 1),
            "no2": _nat_ambient("no2", "no2", cams_no2, 1),
            "so2": _nat_ambient("so2", "so2", cams_so2, 1),
            "o3": _nat_ambient("ozone", "o3", None, 1),
            "co": _nat_ambient("co", "co", None, 2),
        }

        return {
            "city": location_label,
            "resolution_tier": "national_live_hybrid",
            "driver_mode": "cams_weather_heuristic",
            "hours_ago": hours_ago,
            "timestamp_utc": target_ts.isoformat(),
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "nearest_grid_id": f"nat_{lat:.2f}_{lon:.2f}",
            "data_mode": mode_used,
            "total_pm25_ug": round(total_ug, 2),
            "regional_pm25_ug": round(reg_ug, 2),
            "local_pm25_ug": round(local_ug, 2),
            "aqi": aqi,
            "aqi_category": aqi_cat,
            "mass_residual_pct": round(res.mass_residual_pct, 4),
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "wind_speed_ms": round(wind_spd, 2),
            "wind_direction_deg": round(wind_dir, 1),
            "u_wind": round(u_ms, 2),
            "v_wind": round(v_ms, 2),
            "pblh_m": round(pblh_m, 1),
            "repaired_stations_count": len(repaired_ids),
            "ambient_readings": ambient_readings,
            "advisory": {"health_impact": adv_summary, "recommended_action": adv_action},
            "upwind_culprits": culprits,
            "sector_shares_ug": {k: round(v, 3) for k, v in group_ug.items()},
            "sector_shares_pct": {
                g: round(100.0 * group_ug[g] / max(total_ug, 1e-6), 2) for g in POLICY_GROUPS
            },
            "error_bands": error_bands,
            "shap_drivers": shap_drivers,
            "sankey_nodes": sankey_nodes,
            "sankey_links": sankey_links,
            "upwind_plume_geojson": res.upwind_plume_geojson,
        }

    async def attribute(
        self,
        lat: float,
        lon: float,
        city: str | None = None,
        timestamp_utc: str | None = None,
        hours_ago: int = 0,
        mode: str = "auto",
    ) -> dict[str, Any]:
        """Run Stages 3-5 at ANY Indian coordinate (high-res 0.01 deg or National Hybrid)."""
        t0 = time.perf_counter()

        ctx: CityContext | None = None
        if city:
            ctx = self.get_city_context(city)
        else:
            ctx = self.resolve_city_for_point(lat, lon)

        use_live_path = mode != "historical" and not timestamp_utc

        if ctx is None:
            all_india = await self._acquire_all_india_stations(mode=mode if mode != "historical" else "auto")
            past_winds, cams_aq = await self._acquire_point_env(lat, lon, mode=mode)
            eff_mode = "live" if (use_live_path and all_india) else "historical_cached"
            return self._attribute_national(
                lat, lon, all_india, past_winds, cams_aq, hours_ago, eff_mode, t0
            )

        if use_live_path:
            all_india = await self._acquire_all_india_stations(mode=mode)
            past_winds, cams_aq = await self._acquire_point_env(
                ctx.cfg.center_lat, ctx.cfg.center_lon, mode=mode
            )
            city_raw = [
                r
                for r in all_india
                if ctx.cfg.matches_city_station(str(r.get("city", "")))
            ]
            if len(city_raw) >= 2 and past_winds:
                w_idx = max(0, len(past_winds) - 1 - hours_ago)
                w_cur = past_winds[w_idx]
                target_ts = pd.to_datetime(w_cur["timestamp_utc"], utc=True)
                h_slice = past_winds[max(0, w_idx - 11) : w_idx + 1]
                wind_hist_uv = [(float(r["u_wind"]), float(r["v_wind"])) for r in h_slice]

                diurnal_scale = 1.0
                if cams_aq and hours_ago > 0:
                    aq_idx = max(0, len(cams_aq) - 1 - hours_ago)
                    diurnal_scale = float(
                        np.clip(
                            float(cams_aq[aq_idx]["pm2_5"]) / max(float(cams_aq[-1]["pm2_5"]), 5.0),
                            0.55,
                            1.75,
                        )
                    )

                target_raw_city = (
                    self._apply_history_snapshot(city_raw, target_ts, scale_fallback=diurnal_scale)
                    if hours_ago > 0
                    else city_raw
                )
                cleaned_city, repaired_ids = self._detect_and_repair_stations(
                    target_raw_city, ctx=ctx, past_winds=past_winds, target_ts=target_ts
                )
                if len(cleaned_city) >= 2:
                    pm_vals = [float(r["pm2_5_repaired"]) for r in cleaned_city]
                    q15 = float(np.percentile(pm_vals, 15))
                    all_df = pd.DataFrame(all_india)
                    outer_vals: list[float] = []
                    if not all_df.empty and {"latitude", "longitude", "pm2_5"}.issubset(all_df.columns):
                        in_ring = bbox_mask(ctx.cfg.upwind_bbox, all_df) & ~bbox_mask(ctx.cfg.city_bbox, all_df)
                        sub_out = pd.to_numeric(all_df.loc[in_ring, "pm2_5"], errors="coerce")
                        outer_vals = [
                            float(v) * diurnal_scale for v in sub_out if np.isfinite(v) and 1.0 <= v <= 600.0
                        ]

                    c_obs = 0.65 * q15 + 0.35 * float(np.median(outer_vals)) if outer_vals else 0.85 * q15
                    hist_last = ctx.recent_panel[
                        ctx.recent_panel["timestamp_utc"] == ctx.available_timestamps[-1]
                    ]
                    hist_reg = float(hist_last["c_regional_pred"].mean()) if not hist_last.empty else c_obs
                    c_obs_anchor = float(np.clip(0.8 * c_obs + 0.2 * hist_reg, 4.0, 220.0))
                    c_reg_live = ctx.predict_live_regional_stage2(
                        past_winds=past_winds,
                        cleaned_city=cleaned_city,
                        c_reg_obs=c_obs_anchor,
                        target_ts=target_ts,
                    )

                    win_df = self._build_live_window_df(
                        raw_sub=city_raw,
                        cleaned_target=cleaned_city,
                        past_winds=past_winds,
                        w_idx=w_idx,
                        cams_aq=cams_aq,
                        c_reg_target=c_reg_live,
                        default_no2=22.0,
                        default_so2=8.0,
                        target_ts=target_ts,
                    )
                    live_meteo = {
                        "u_wind": float(w_cur["u_wind"]),
                        "v_wind": float(w_cur["v_wind"]),
                        "wind_speed_10m": float(w_cur["wind_speed_10m"]),
                        "pblh_filled": float(w_cur["pblh_m"]),
                        "temperature_2m": float(w_cur.get("temperature_2m", 26.0)),
                        "relative_humidity_2m": float(w_cur.get("relative_humidity_2m", 60.0)),
                        "precipitation": float(w_cur.get("precipitation", 0.0)),
                        "c_regional_pred": c_reg_live,
                    }
                    return self._attribute_from_city_window(
                        ctx,
                        lat,
                        lon,
                        win_df,
                        live_meteo,
                        target_ts,
                        wind_hist_uv,
                        "live",
                        hours_ago,
                        len(repaired_ids),
                        t0,
                    )

        # Fallback historical archive window (honoring hours_ago when timestamp is absent)
        if timestamp_utc:
            target_ts = ctx.resolve_timestamp(timestamp_utc)
        else:
            ts_pos = max(0, len(ctx.available_timestamps) - 1 - hours_ago)
            target_ts = pd.Timestamp(ctx.available_timestamps[ts_pos])

        ts_idx = ctx.available_timestamps.index(target_ts)
        start_idx = max(0, ts_idx - 10)
        win_ts = ctx.available_timestamps[start_idx : ts_idx + 1 : 2]
        if target_ts not in win_ts:
            win_ts = [*win_ts[:-1], target_ts] if win_ts else [target_ts]

        win_df = ctx.recent_panel[ctx.recent_panel["timestamp_utc"].isin(win_ts)]
        meteo_row = win_df[win_df["timestamp_utc"] == target_ts].iloc[0]
        return self._attribute_from_city_window(
            ctx, lat, lon, win_df, meteo_row, target_ts, None, "historical_cached", hours_ago, 0, t0
        )

    def simulate(
        self,
        lat: float,
        lon: float,
        multipliers: dict[str, float],
        city: str | None = None,
        timestamp_utc: str | None = None,
    ) -> dict[str, Any]:
        """Run fast counterfactual policy sliders anchored to current Stage 3 attribution."""
        t0 = time.perf_counter()
        scope_slug: str | None = None
        if city:
            scope_slug = get_airshed_config(city).ue_slug
        else:
            resolved_ctx = self.resolve_city_for_point(lat, lon)
            if resolved_ctx is not None:
                scope_slug = resolved_ctx.cfg.ue_slug

        ts_req = timestamp_utc or "__latest__"
        cached = self._get_cov_cache(lat, lon, ts_req, scope_slug=scope_slug)

        if cached is not None:
            (
                cov_alpha,
                d_query_12,
                c_reg_prior,
                _meteo,
                baseline_ug,
                shap_drivers,
                species_fracs,
                city_label,
            ) = cached
            target_ts = (
                pd.to_datetime(timestamp_utc, utc=True)
                if timestamp_utc
                else pd.Timestamp.now(UTC).floor("h")
            )
        else:
            if scope_slug is None and city is None:
                all_in = self._ttl_cache.get(CPCB_ALL_INDIA_CACHE_KEY) or _parse_local_cpcb_snapshot()
                hours_ago_req = 0
                if timestamp_utc:
                    ts_req_dt = pd.to_datetime(timestamp_utc, utc=True).floor("h")
                    hours_ago_req = max(
                        0,
                        min(72, round((pd.Timestamp.now(UTC).floor("h") - ts_req_dt).total_seconds() / 3600.0)),
                    )
                pw, aq, _ = self._lookup_cached_point_env(lat, lon)
                self._attribute_national(lat, lon, all_in, pw, aq, hours_ago_req, "live", t0)
                cached = self._get_cov_cache(lat, lon, "__latest__", scope_slug="national")
                assert cached is not None
                (
                    cov_alpha,
                    d_query_12,
                    c_reg_prior,
                    _meteo,
                    baseline_ug,
                    shap_drivers,
                    species_fracs,
                    city_label,
                ) = cached
                target_ts = (
                    pd.to_datetime(timestamp_utc, utc=True)
                    if timestamp_utc
                    else pd.Timestamp.now(UTC).floor("h")
                )
            else:
                ctx = self.get_city_context(city)
                target_ts = ctx.resolve_timestamp(timestamp_utc)
                ts_idx = ctx.available_timestamps.index(target_ts)
                start_idx = max(0, ts_idx - 22)
                win_ts = ctx.available_timestamps[start_idx : ts_idx + 1 : 2]
                if target_ts not in win_ts:
                    win_ts = [*win_ts[:-1], target_ts] if win_ts else [target_ts]
                win_df = ctx.recent_panel[ctx.recent_panel["timestamp_utc"].isin(win_ts)]
                meteo_row = win_df[win_df["timestamp_utc"] == target_ts].iloc[0]
                res = ctx.assimilator.attribute_point(
                    lat=lat,
                    lon=lon,
                    window_station_records=win_df,
                    query_u_ms=float(meteo_row["u_wind"]),
                    query_v_ms=float(meteo_row["v_wind"]),
                    query_pblh_m=float(meteo_row["pblh_filled"]),
                    query_timestamp_utc=target_ts,
                    query_c_regional_prior=float(meteo_row["c_regional_pred"]),
                )
                cov_alpha = res.cov_alpha
                c_reg_prior = float(meteo_row["c_regional_pred"])
                baseline_ug = {g: 0.0 for g in POLICY_GROUPS}
                for sec, val in zip(SECTORS, res.sector_ug_m3):
                    baseline_ug[UE_SECTOR_TO_GROUP[sec]] += float(val)
                baseline_ug["regional"] = float(res.regional_ug_m3)
                d_query_12 = ctx.dispersion.transfer_matrix(
                    [lat],
                    [lon],
                    u_ms=float(meteo_row["u_wind"]),
                    v_ms=float(meteo_row["v_wind"]),
                    pblh_m=float(meteo_row["pblh_filled"]),
                    timestamp_utc=target_ts,
                )[0]
                meteo_dict = {
                    "u_wind": float(meteo_row["u_wind"]),
                    "v_wind": float(meteo_row["v_wind"]),
                    "wind_speed_10m": float(meteo_row["wind_speed_10m"]),
                    "pblh_filled": float(meteo_row["pblh_filled"]),
                    "temperature_2m": float(meteo_row["temperature_2m"]),
                    "relative_humidity_2m": float(meteo_row["relative_humidity_2m"]),
                    "precipitation": float(meteo_row["precipitation"]),
                    "c_regional_pred": c_reg_prior,
                }
                feat_row = ctx.build_surrogate_feature_row(lat, lon, meteo_dict, target_ts)
                shap_drivers = (
                    ctx.shap_explainer.explain_point(feat_row, top_k=3)[0]
                    if ctx.shap_explainer is not None
                    else {}
                )
                species_fracs = ctx.group_species_fracs
                city_label = ctx.cfg.city_name
                self._put_cov_cache(
                    ctx.cfg.ue_slug,
                    lat,
                    lon,
                    target_ts.isoformat(),
                    cov_alpha,
                    d_query_12,
                    c_reg_prior,
                    meteo_dict,
                    baseline_ug,
                    shap_drivers,
                    species_fracs,
                    city_label,
                )

        has_policy = any(abs(float(multipliers.get(g, 1.0)) - 1.0) > 1e-4 for g in POLICY_GROUPS)
        surr_overrides: dict[str, float] | None = None
        if has_policy:
            sim_ctx = (
                self.get_city_context(city)
                if city
                else (self.resolve_city_for_point(lat, lon) if scope_slug and scope_slug != "national" else None)
            )
            if sim_ctx is not None and sim_ctx.surrogate is not None and _meteo:
                feat_base = sim_ctx.build_surrogate_feature_row(lat, lon, _meteo, target_ts)
                feat_mod = dict(feat_base)
                m_tr = float(min(max(multipliers.get("transport", 1.0), 0.0), 2.0))
                m_ind = float(min(max(multipliers.get("industry", 1.0), 0.0), 2.0))
                m_dst = float(min(max(multipliers.get("dust", 1.0), 0.0), 2.0))
                m_wst = float(min(max(multipliers.get("waste", 1.0), 0.0), 2.0))
                m_reg = float(min(max(multipliers.get("regional", 1.0), 0.0), 2.0))
                feat_mod["prior_3km_road"] = feat_base["prior_3km_road"] * m_tr
                feat_mod["prior_3km_ind"] = feat_base["prior_3km_ind"] * m_ind
                feat_mod["prior_3km_dust"] = feat_base["prior_3km_dust"] * m_dst
                feat_mod["prior_3km_waste"] = feat_base["prior_3km_waste"] * m_wst
                local_base = sum(max(0.0, float(baseline_ug.get(g, 0.0))) for g in POLICY_GROUPS if g != "regional")
                local_scaled = sum(
                    max(0.0, float(baseline_ug.get(g, 0.0))) * float(min(max(multipliers.get(g, 1.0), 0.0), 2.0))
                    for g in POLICY_GROUPS
                    if g != "regional"
                )
                loc_ratio = local_scaled / local_base if local_base > 0.25 else 1.0
                feat_mod["prior_cell_pm25"] = feat_base["prior_cell_pm25"] * loc_ratio
                feat_mod["prior_3km_pm25"] = feat_base["prior_3km_pm25"] * loc_ratio
                feat_mod["upwind_3km_pm25"] = feat_base["upwind_3km_pm25"] * loc_ratio
                feat_mod["c_regional_pred"] = feat_base["c_regional_pred"] * m_reg
                pred_b, _ = sim_ctx.surrogate.predict_single(feat_base)
                pred_m, _ = sim_ctx.surrogate.predict_single(feat_mod)
                surr_overrides = {}
                for grp in POLICY_GROUPS:
                    b_val = max(0.0, float(baseline_ug.get(grp, 0.0)))
                    mult_g = float(min(max(multipliers.get(grp, 1.0), 0.0), 2.0))
                    if mult_g == 0.0 or b_val == 0.0:
                        surr_overrides[grp] = 0.0
                        continue
                    s_ratio = float(pred_m[grp]) / max(float(pred_b[grp]), 0.25)
                    blended = 0.72 * (b_val * mult_g) + 0.28 * (b_val * s_ratio)
                    if mult_g < 1.0:
                        blended = min(b_val, max(0.0, blended))
                    elif mult_g > 1.0:
                        blended = max(b_val, min(b_val * 2.0, blended))
                    surr_overrides[grp] = blended

        scenario = simulate_policy_scenario(
            baseline_ug,
            multipliers,
            secondary_coupling=0.14 if has_policy else 0.0,
            surrogate_sector_overrides=surr_overrides,
        )

        scaled_d_12 = d_query_12.copy()
        for grp, idxs in _GROUP_TO_UE_INDICES.items():
            b_v = max(float(baseline_ug.get(grp, 0.0)), 1e-6)
            eff_mult = scenario.simulated_sectors_ug.get(grp, 0.0) / b_v if baseline_ug.get(grp, 0.0) > 1e-6 else float(min(max(multipliers.get(grp, 1.0), 0.0), 2.0))
            for idx in idxs:
                scaled_d_12[idx] *= eff_mult
        reg_base_v = max(float(baseline_ug.get("regional", 0.0)), 1e-6)
        reg_eff_mult = scenario.simulated_sectors_ug.get("regional", 0.0) / reg_base_v if baseline_ug.get("regional", 0.0) > 1e-6 else float(min(max(multipliers.get("regional", 1.0), 0.0), 2.0))

        error_bands = compute_sankey_error_bands(
            scenario.simulated_sectors_ug,
            cov_alpha=cov_alpha,
            sector_d_12=scaled_d_12,
            c_regional_prior=c_reg_prior * reg_eff_mult,
        )
        sankey_nodes, sankey_links = build_sankey_graph(
            scenario.simulated_sectors_ug, error_bands, shap_drivers, species_fracs
        )

        return {
            "city": city_label,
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
            "model_mode": scenario.model_mode,
        }

    def health(self, city: str | None = None) -> dict[str, Any]:
        """Return city health telemetry, live/repaired stations, trained roster, and map layers."""
        ctx = self.get_city_context(city)
        pts = []
        if not ctx.point_sources_df.empty:
            sub_pts = ctx.point_sources_df[ctx.point_sources_df["sourceType"] == "point-source"].head(80)
            pts = sub_pts[
                ["id", "name", "sector", "subsector", "longitude", "latitude", "emissions_tpy", "in_city_grid"]
            ].to_dict(orient="records")

        fires = []
        if not ctx.firms_df.empty:
            fires = (
                ctx.firms_df[["latitude", "longitude", "frp", "acq_date"]]
                .head(150)
                .to_dict(orient="records")
            )

        # Merge cached live status / repaired flags onto city stations when available
        live_all = self._ttl_cache.get(CPCB_ALL_INDIA_CACHE_KEY) or []
        city_live = [
            r for r in live_all if ctx.cfg.matches_city_station(str(r.get("city", "")))
        ]
        stations_out = ctx.latest_stations
        if len(city_live) >= 2:
            cleaned_city, _ = self._detect_and_repair_stations(city_live)
            stations_out = [
                {
                    "station_id": str(r.get("station_name") or r.get("station_id")),
                    "latitude": float(r["latitude"]),
                    "longitude": float(r["longitude"]),
                    "pm2_5_cleaned": float(r["pm2_5_repaired"]),
                    "c_regional_pred": round(ctx.latest_stations[0]["c_regional_pred"], 2)
                    if ctx.latest_stations
                    else 25.0,
                    "status": r["status"],
                    "pm10": _opt_round(r.get("pm10"), 1),
                    "no2": _opt_round(r.get("no2"), 1),
                    "so2": _opt_round(r.get("so2"), 1),
                    "co": _opt_round(r.get("co"), 2),
                    "ozone": _opt_round(r.get("ozone"), 1),
                    "nh3": _opt_round(r.get("nh3"), 1),
                }
                for r in cleaned_city
            ]

        return {
            "status": "ok",
            "city": ctx.cfg.city_name,
            "center_lat": ctx.cfg.center_lat,
            "center_lon": ctx.cfg.center_lon,
            "grid_cells": len(ctx.grid_heatmap),
            "station_count": len(stations_out),
            "repaired_fraction": round(ctx.repaired_fraction, 4),
            "data_freshness_utc": pd.Timestamp(ctx.available_timestamps[-1]).isoformat(),
            "configured_cities": [c.city_name for c in CITY_REGISTRY.values()],
            "trained_cities": self._trained_cities_cache,
            "available_timestamps": [pd.Timestamp(t).isoformat() for t in ctx.available_timestamps[-72:]],
            "live_cache_enabled": True,
            "artifacts_loaded": {
                "airshed_grid": not ctx.grid_df.empty,
                "stage1_dae": ctx.has_stage1_dae,
                "stage2_regional": ctx.has_stage2_regional,
                "stage3_params": ctx.has_stage3,
                "stage4_surrogate": ctx.surrogate is not None,
                "stage5_shap": ctx.shap_explainer is not None,
            },
            "grid_heatmap": ctx.grid_heatmap.drop(columns=["grid_id"]).to_dict(orient="records"),
            "stations": stations_out,
            "point_sources": pts,
            "firms_fires": fires,
        }

    async def india_overview(self, force_refresh: bool = False, hours_ago: int = 0) -> dict[str, Any]:
        """Return All-India live CPCB (~573), repaired flags, CAMS grid, wind grid, & FIRMS."""
        raw_stations: list[dict[str, Any]] = []
        if not force_refresh:
            cached = self._ttl_cache.get(CPCB_ALL_INDIA_CACHE_KEY)
            if cached is not None:
                raw_stations = cached

        if not raw_stations:
            try:
                raw_stations = await asyncio.wait_for(
                    fetch_live_cpcb_all_india(cache=self._ttl_cache, force_refresh=force_refresh),
                    timeout=6.5,
                )
            except (httpx.HTTPError, TimeoutError, json.JSONDecodeError, OSError) as exc:
                logger.warning("Falling back to local All-India CPCB snapshot (%s)", exc)
                raw_stations = _parse_local_cpcb_snapshot()
                if raw_stations:
                    self._ttl_cache.set(CPCB_ALL_INDIA_CACHE_KEY, raw_stations)

        env_grid = self._ttl_cache.get(INDIA_ENV_GRID_CACHE_KEY) or self._ttl_cache.get("india_env_grid:6x6")
        if env_grid is None and force_refresh:
            try:
                env_grid = await asyncio.wait_for(
                    fetch_india_wind_and_cams_grid(cache=self._ttl_cache, force_refresh=True),
                    timeout=6.0,
                )
            except (httpx.HTTPError, TimeoutError, json.JSONDecodeError, OSError):
                env_grid = None

        wind_grid_out = (env_grid or {}).get("wind_grid", {})
        cams_points_out = (env_grid or {}).get("cams_points", [])
        history_frames = (env_grid or {}).get("history") or []
        nat_cams_scale = 1.0
        target_ts_dt = pd.Timestamp.now(UTC).floor("h") - pd.Timedelta(hours=hours_ago)

        if history_frames:
            f_idx = max(0, len(history_frames) - 1 - hours_ago)
            frame = history_frames[f_idx]
            last_f = history_frames[-1]
            if frame.get("timestamp_utc"):
                target_ts_dt = pd.to_datetime(frame["timestamp_utc"], utc=True)
            lats_g = wind_grid_out.get("lats", [])
            lons_g = wind_grid_out.get("lons", [])
            if frame.get("u") and frame.get("v"):
                wind_grid_out = {"lats": lats_g, "lons": lons_g, "u": frame["u"], "v": frame["v"]}
            if frame.get("pm2_5") and lats_g and lons_g:
                pt_lats = [la for la in lats_g for _ in lons_g]
                pt_lons = [lo for _ in lats_g for lo in lons_g]
                n_pts = len(pt_lats)
                f_dus = frame.get("dust") or [4.0] * n_pts
                f_p10 = frame.get("pm10") or [None] * n_pts
                f_no2 = frame.get("no2") or [None] * n_pts
                f_so2 = frame.get("so2") or [None] * n_pts
                f_o3 = frame.get("o3") or [None] * n_pts
                f_co = frame.get("co") or [None] * n_pts
                cams_points_out = [
                    {
                        "lat": la,
                        "lon": lo,
                        "pm2_5": pm_v,
                        "dust": du_v,
                        **(
                            {
                                "pm10": p10_v,
                                "no2": n2_v,
                                "so2": s2_v,
                                "o3": o3_v,
                                "co": co_v,
                            }
                            if p10_v is not None
                            else {}
                        ),
                    }
                    for la, lo, pm_v, du_v, p10_v, n2_v, s2_v, o3_v, co_v in zip(
                        pt_lats, pt_lons, frame["pm2_5"], f_dus, f_p10, f_no2, f_so2, f_o3, f_co
                    )
                ]
            if hours_ago > 0 and frame.get("pm2_5") and last_f.get("pm2_5"):
                nat_cams_scale = float(
                    np.clip(np.mean(frame["pm2_5"]) / max(float(np.mean(last_f["pm2_5"])), 5.0), 0.55, 1.75)
                )

        india_raw = [
            s
            for s in raw_stations
            if s.get("latitude") is not None
            and s.get("longitude") is not None
            and 6.5 <= float(s["latitude"]) <= 37.5
            and 68.0 <= float(s["longitude"]) <= 97.5
        ]
        if hours_ago > 0:
            india_raw = self._apply_history_snapshot(india_raw, target_ts_dt, scale_fallback=nat_cams_scale)
        cleaned_all, repaired_ids = self._detect_and_repair_stations(india_raw)

        stations_out: list[dict[str, Any]] = []
        distinct_cities: set[str] = set()
        timestamps: list[str] = []

        for s in cleaned_all:
            city_name = str(s.get("city") or "").strip()
            if city_name:
                distinct_cities.add(city_name)
            if s.get("timestamp_utc"):
                timestamps.append(str(s["timestamp_utc"]))

            pm_val = s.get("pm2_5")
            pm_rep = float(s["pm2_5_repaired"])
            est_pm = float(pm_val) if pm_val is not None and np.isfinite(float(pm_val)) else pm_rep
            aqi, aqi_cat = compute_cpcb_pm25_aqi(est_pm)
            stations_out.append(
                {
                    "station_id": s.get("station_id"),
                    "station_name": s.get("station_name"),
                    "city": city_name,
                    "state": s.get("state"),
                    "latitude": round(float(s["latitude"]), 5),
                    "longitude": round(float(s["longitude"]), 5),
                    "pm2_5": round(float(pm_val), 1) if pm_val is not None else None,
                    "pm2_5_repaired": round(pm_rep, 1),
                    "status": s["status"],
                    "pm10": _opt_round(s.get("pm10"), 1),
                    "no2": _opt_round(s.get("no2"), 1),
                    "so2": _opt_round(s.get("so2"), 1),
                    "co": _opt_round(s.get("co"), 2),
                    "ozone": _opt_round(s.get("ozone"), 1),
                    "nh3": _opt_round(s.get("nh3"), 1),
                    "aqi": aqi,
                    "aqi_category": aqi_cat,
                    "timestamp_utc": s.get("timestamp_utc"),
                }
            )

        trained = set(list_trained_cities())
        cities_summary: list[dict[str, Any]] = []
        for cfg in CITY_REGISTRY.values():
            matches = [
                st
                for st in stations_out
                if cfg.matches_city_station(st["city"]) and st["pm2_5"] is not None
            ]
            mean_pm = float(np.mean([float(m["pm2_5"]) for m in matches])) if matches else None
            max_pm = float(np.max([float(m["pm2_5"]) for m in matches])) if matches else None
            aqi_c, aqi_cat_c = compute_cpcb_pm25_aqi(mean_pm) if mean_pm is not None else (None, "No Live PM2.5")
            cities_summary.append(
                {
                    "city": cfg.city_name,
                    "slug": cfg.ue_slug,
                    "center_lat": cfg.center_lat,
                    "center_lon": cfg.center_lon,
                    "trained": cfg.city_name in trained,
                    "api_key_required": False,
                    "station_count": len(matches),
                    "mean_pm25": round(mean_pm, 1) if mean_pm is not None else None,
                    "max_pm25": round(max_pm, 1) if max_pm is not None else None,
                    "aqi": aqi_c,
                    "aqi_category": aqi_cat_c,
                }
            )

        ct_df, firms_df = self._get_india_tables()
        pts_list: list[dict[str, Any]] = []
        if not ct_df.empty:
            pt_sub = ct_df[ct_df["sourceType"] == "point-source"].head(900)
            pts_list = pt_sub[
                ["id", "name", "sector", "subsector", "longitude", "latitude", "emissions_tpy"]
            ].to_dict(orient="records")

        fires_list: list[dict[str, Any]] = []
        if not firms_df.empty:
            f_sub = firms_df.sort_values("frp", ascending=False).head(500)
            fires_list = f_sub[["latitude", "longitude", "frp", "acq_date"]].to_dict(orient="records")

        return {
            "status": "ok",
            "api_key_required": False,
            "source_note": (
                "All-India always-live feed (0 API keys): CPCB All-India RSS + "
                "Open-Meteo CAMS Air Quality + NASA FIRMS VIIRS 7d + Climate TRACE"
            ),
            "hours_ago": hours_ago,
            "total_stations": len(stations_out),
            "total_cities": len(distinct_cities),
            "data_freshness_utc": target_ts_dt.isoformat() if hours_ago > 0 else (max(timestamps) if timestamps else None),
            "repaired_station_ids": repaired_ids[:60],
            "wind_grid": wind_grid_out,
            "cams_points": cams_points_out,
            "cities": cities_summary,
            "stations": stations_out,
            "point_sources": pts_list,
            "firms_fires": fires_list,
        }
