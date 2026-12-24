"""In-memory multi-city runtime engine with live CPCB/Open-Meteo caching & All-India overview."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from collections import OrderedDict
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

from ml.config import (
    CITY_REGISTRY,
    ROOT_DIR,
    AirshedConfig,
    get_airshed_config,
    list_trained_cities,
)
from ml.ingestion.fetch_live import (
    SQLiteTTLCache,
    fetch_firms_recent,
    fetch_live_cpcb_all_india,
    fetch_openmeteo_spatial_grid,
)
from ml.ingestion.load_priors import SECTORS, load_climate_trace_sources, load_firms_fires
from ml.ingestion.spatial_index import AirshedSpatialIndex, bbox_mask, latlon_to_local_km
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

CPCB_SNAPSHOT_PATH = ROOT_DIR / "data" / "raw" / "cpcb_openaq" / "cpcb_live_snapshot.json"


def _parse_local_cpcb_snapshot(snap_path: Path = CPCB_SNAPSHOT_PATH) -> list[dict[str, Any]]:
    """Parse bundled All-India CPCB snapshot JSON when live endpoint times out."""
    if not snap_path.exists():
        return []
    raw = json.loads(snap_path.read_text(encoding="utf-8"))
    ist = timezone(timedelta(hours=5, minutes=30))
    stations: list[dict[str, Any]] = []
    for state in raw.get("country", []):
        state_name = state.get("stateId")
        for city_obj in state.get("citiesInState", []):
            city_name = city_obj.get("cityId")
            for st in city_obj.get("stationsInCity", []):
                lat, lon = st.get("latitude"), st.get("longitude")
                if lat is None or lon is None:
                    continue
                pols: dict[str, float | None] = {}
                for p in st.get("pollutants", []):
                    val_s = str(p.get("avg", "")).strip()
                    if not val_s or val_s.upper() in {"NA", "NAN", "NULL", "-"}:
                        pols[p["indexId"]] = None
                    else:
                        try:
                            pols[p["indexId"]] = float(val_s)
                        except ValueError:
                            pols[p["indexId"]] = None
                ts_iso = None
                if st.get("lastUpdate"):
                    try:
                        dt = datetime.strptime(str(st["lastUpdate"]).strip(), "%d-%m-%Y %H:%M:%S")
                        ts_iso = dt.replace(tzinfo=ist).astimezone(UTC).isoformat()
                    except ValueError:
                        ts_iso = None
                stations.append(
                    {
                        "state": state_name,
                        "city": city_name,
                        "station_id": st.get("siteId"),
                        "station_name": st.get("stationName"),
                        "latitude": float(lat),
                        "longitude": float(lon),
                        "timestamp_utc": ts_iso,
                        "pm2_5": pols.get("PM2.5"),
                        "pm10": pols.get("PM10"),
                        "no2": pols.get("NO2"),
                        "so2": pols.get("SO2"),
                        "co": pols.get("CO"),
                        "ozone": pols.get("OZONE"),
                        "nh3": pols.get("NH3"),
                    }
                )
    return stations


class CityContext:
    """Preloaded per-city airshed grids, Stages 1-5 models, and trailing station panel."""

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

        self.grid_heatmap = (
            self.grid_df.groupby(["grid_id", "midlong", "midlat"], as_index=False)["pm2_5_tpy"].sum()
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

        s2_full = pd.read_parquet(s2_path)
        s2_full["timestamp_utc"] = pd.to_datetime(s2_full["timestamp_utc"], utc=True)
        cutoff = s2_full["timestamp_utc"].max() - pd.Timedelta(days=14)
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
        calib = float(np.load(s3_path)["kernel_calibration"]) if self.has_stage3 else 0.39
        self.dispersion = VectorizedDispersionModel(
            grid_df=self.grid_df,
            point_sources_df=self.point_sources_df,
            firms_df=self.firms_df,
            city=self.cfg.city_name,
            kernel_calibration=calib,
        )
        self.assimilator = BayesianMAPAssimilator(self.dispersion)

        s4_path = art_dir / "stage4_surrogate.joblib"
        self.surrogate = PerSectorSurrogate.load(s4_path) if s4_path.exists() else None
        self.shap_explainer = Stage5ShapExplainer(self.surrogate) if self.surrogate is not None else None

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

    def build_sankey(
        self,
        group_ug: dict[str, float],
        error_bands: dict[str, dict[str, float]],
        shap_drivers: dict[str, list[dict[str, Any]]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Construct 3-tier Sankey graph: Sources -> Pollutants -> Receptor AQI (zero orphan nodes)."""
        total_pm = max(sum(group_ug.values()), 1e-6)
        aqi, _aqi_cat = compute_cpcb_pm25_aqi(total_pm)
        area_node = f"Receptor PM2.5 · AQI {aqi}"

        pollutant_totals: dict[str, float] = {p: 0.0 for p in POLLUTANT_NODES}
        links: list[dict[str, Any]] = []
        nodes: list[dict[str, Any]] = []

        for grp in POLICY_GROUPS:
            val = max(0.0, float(group_ug.get(grp, 0.0)))
            if val < 0.08:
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
                f_fprm, f_pec, f_poa = self.group_species_fracs[grp]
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
    """Multi-city coordinator handling live feeds, cached inference, and All-India overview."""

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
            ],
        ] = OrderedDict()
        self._india_priors: dict[str, list[dict[str, Any]]] | None = None

        # Preload default city immediately so cold health/attribute check is <50 ms
        self.get_city_context(self.default_city)

    def get_city_context(self, city: str | None = None) -> CityContext:
        cfg = get_airshed_config(city or self.default_city)
        if cfg.ue_slug not in self._contexts:
            self._contexts[cfg.ue_slug] = CityContext(cfg.city_name)
        return self._contexts[cfg.ue_slug]

    def _put_cov_cache(
        self,
        city_slug: str,
        lat: float,
        lon: float,
        ts_key: str,
        cov_alpha: np.ndarray,
        d_query_12: np.ndarray,
        c_reg_prior: float,
        meteo_dict: dict[str, float],
        group_ug: dict[str, float],
        shap_drivers: dict[str, list[dict[str, Any]]],
    ) -> None:
        for key_ts in (ts_key, "__latest__"):
            key = (city_slug, round(lat, 4), round(lon, 4), key_ts)
            self._cov_cache[key] = (
                cov_alpha,
                d_query_12,
                float(c_reg_prior),
                meteo_dict,
                dict(group_ug),
                shap_drivers,
            )
            self._cov_cache.move_to_end(key)
        while len(self._cov_cache) > 256:
            self._cov_cache.popitem(last=False)

    def _get_cov_cache(
        self,
        city_slug: str,
        lat: float,
        lon: float,
        ts_key: str,
    ) -> (
        tuple[
            np.ndarray,
            np.ndarray,
            float,
            dict[str, float],
            dict[str, float],
            dict[str, list[dict[str, Any]]],
        ]
        | None
    ):
        key = (city_slug, round(lat, 4), round(lon, 4), ts_key)
        if key in self._cov_cache:
            return self._cov_cache[key]
        fallback_key = (city_slug, round(lat, 4), round(lon, 4), "__latest__")
        return self._cov_cache.get(fallback_key)

    async def _acquire_live_inputs(
        self, ctx: CityContext, mode: str
    ) -> tuple[list[dict[str, Any]], dict[str, float]] | None:
        if mode == "historical":
            return None

        om_key = f"openmeteo_spatial:{ctx.cfg.center_lat:.2f}:{ctx.cfg.center_lon:.2f}"
        cached_india = self._ttl_cache.get("cpcb_live:all_india")
        cached_om = self._ttl_cache.get(om_key)
        if cached_india is not None and cached_om is not None:
            return cached_india, cached_om

        if mode == "auto":
            return None

        try:
            all_india, meteo = await asyncio.wait_for(
                asyncio.gather(
                    fetch_live_cpcb_all_india(cache=self._ttl_cache),
                    fetch_openmeteo_spatial_grid(
                        ctx.cfg.center_lat, ctx.cfg.center_lon, cache=self._ttl_cache
                    ),
                ),
                timeout=8.0,
            )
            # Non-blocking best-effort FIRMS refresh into SQLite cache
            try:
                await asyncio.wait_for(
                    fetch_firms_recent(city=ctx.cfg.city_name, cache=self._ttl_cache),
                    timeout=3.0,
                )
            except (httpx.HTTPError, TimeoutError, OSError) as exc:
                logger.debug("Optional FIRMS live refresh skipped for %s: %s", ctx.cfg.city_name, exc)
            return all_india, meteo
        except (httpx.HTTPError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            logger.warning("Live fetch unavailable for %s (%s); using historical fallback", ctx.cfg.city_name, exc)
            return None

    def _attribute_from_window(
        self,
        ctx: CityContext,
        lat: float,
        lon: float,
        win_df: pd.DataFrame,
        meteo_row: dict[str, float] | pd.Series,
        target_ts: pd.Timestamp,
        data_mode: str,
        t0: float,
    ) -> dict[str, Any]:
        u_ms = float(meteo_row["u_wind"])
        v_ms = float(meteo_row["v_wind"])
        pblh_m = float(meteo_row["pblh_filled"])
        wind_spd = float(meteo_row["wind_speed_10m"])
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
        )

        group_ug: dict[str, float] = {g: 0.0 for g in POLICY_GROUPS}
        for sec, val in zip(SECTORS, stage3_res.sector_ug_m3):
            group_ug[UE_SECTOR_TO_GROUP[sec]] += float(val)
        group_ug["regional"] = float(stage3_res.regional_ug_m3)

        feat_row = ctx.build_surrogate_feature_row(lat, lon, meteo_row, target_ts)
        shap_drivers: dict[str, list[dict[str, Any]]] = {}
        if ctx.shap_explainer is not None:
            shap_drivers, _ = ctx.shap_explainer.explain_point(feat_row, top_k=3)

        d_query_12 = ctx.dispersion.transfer_matrix(
            [lat], [lon], u_ms=u_ms, v_ms=v_ms, pblh_m=pblh_m, timestamp_utc=target_ts
        )[0]
        meteo_dict = {
            "u_wind": u_ms,
            "v_wind": v_ms,
            "wind_speed_10m": wind_spd,
            "pblh_filled": pblh_m,
            "temperature_2m": float(meteo_row.get("temperature_2m", 26.0)),
            "relative_humidity_2m": float(meteo_row.get("relative_humidity_2m", 60.0)),
            "precipitation": float(meteo_row.get("precipitation", 0.0)),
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
        )

        error_bands = compute_sankey_error_bands(
            group_ug,
            cov_alpha=stage3_res.cov_alpha,
            sector_d_12=d_query_12,
            c_regional_prior=c_reg_prior,
        )
        sankey_nodes, sankey_links = ctx.build_sankey(group_ug, error_bands, shap_drivers)

        total_ug = float(sum(group_ug.values()))
        reg_ug = float(group_ug["regional"])
        local_ug = max(0.0, total_ug - reg_ug)
        aqi, aqi_cat = compute_cpcb_pm25_aqi(total_ug)
        nearest = ctx.spatial_idx.nearest_cell(lat, lon)
        shares_pct = {
            g: round(100.0 * group_ug[g] / max(total_ug, 1e-6), 2) for g in POLICY_GROUPS
        }

        return {
            "city": ctx.cfg.city_name,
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
            "sector_shares_ug": {k: round(v, 3) for k, v in group_ug.items()},
            "sector_shares_pct": shares_pct,
            "error_bands": error_bands,
            "shap_drivers": shap_drivers,
            "sankey_nodes": sankey_nodes,
            "sankey_links": sankey_links,
            "upwind_plume_geojson": stage3_res.upwind_plume_geojson,
        }

    async def attribute(
        self,
        lat: float,
        lon: float,
        city: str | None = None,
        timestamp_utc: str | None = None,
        mode: str = "auto",
    ) -> dict[str, Any]:
        """Run Stages 3-5 on live or historical cached telemetry (<500 ms interactive)."""
        t0 = time.perf_counter()
        ctx = self.get_city_context(city)

        # Explicit historical timestamp overrides live unless caller explicitly sets mode=live
        use_live_path = mode == "live" or (mode == "auto" and not timestamp_utc)
        if use_live_path:
            live_bundle = await self._acquire_live_inputs(ctx, mode=mode)
            if live_bundle is not None:
                all_india, meteo = live_bundle
                city_rows = [
                    r
                    for r in all_india
                    if ctx.cfg.cpcb_city_query in str(r.get("city", "")).lower()
                    and r.get("pm2_5") is not None
                    and np.isfinite(float(r["pm2_5"]))
                    and 1.0 <= float(r["pm2_5"]) <= 900.0
                ]
                if len(city_rows) >= 2:
                    pm_vals = [float(r["pm2_5"]) for r in city_rows]
                    q15 = float(np.percentile(pm_vals, 15))
                    all_df = pd.DataFrame(all_india)
                    outer_vals: list[float] = []
                    if not all_df.empty and {"latitude", "longitude", "pm2_5"}.issubset(all_df.columns):
                        in_ring = bbox_mask(ctx.cfg.upwind_bbox, all_df) & ~bbox_mask(ctx.cfg.city_bbox, all_df)
                        sub_out = pd.to_numeric(all_df.loc[in_ring, "pm2_5"], errors="coerce")
                        outer_vals = [float(v) for v in sub_out if np.isfinite(v) and 1.0 <= v <= 600.0]

                    c_obs = 0.65 * q15 + 0.35 * float(np.median(outer_vals)) if outer_vals else 0.85 * q15
                    hist_last = ctx.recent_panel[
                        ctx.recent_panel["timestamp_utc"] == ctx.available_timestamps[-1]
                    ]
                    hist_reg = float(hist_last["c_regional_pred"].mean()) if not hist_last.empty else c_obs
                    c_reg_live = float(np.clip(0.75 * c_obs + 0.25 * hist_reg, 4.0, 220.0))

                    parsed_ts = [
                        pd.to_datetime(r["timestamp_utc"], utc=True)
                        for r in city_rows
                        if r.get("timestamp_utc")
                    ]
                    target_ts = max(parsed_ts) if parsed_ts else pd.Timestamp.now(UTC).floor("h")
                    win_df = pd.DataFrame(
                        [
                            {
                                "timestamp_utc": target_ts,
                                "station_id": str(r.get("station_id") or r.get("station_name")),
                                "latitude": float(r["latitude"]),
                                "longitude": float(r["longitude"]),
                                "u_wind": float(meteo["u_wind"]),
                                "v_wind": float(meteo["v_wind"]),
                                "pblh_filled": float(meteo["pblh_m"]),
                                "pm2_5_cleaned": float(r["pm2_5"]),
                                "c_regional_pred": c_reg_live,
                                "no2": r.get("no2"),
                                "so2": r.get("so2"),
                            }
                            for r in city_rows
                        ]
                    )
                    live_meteo = {
                        "u_wind": float(meteo["u_wind"]),
                        "v_wind": float(meteo["v_wind"]),
                        "wind_speed_10m": float(meteo["wind_speed_10m"]),
                        "pblh_filled": float(meteo["pblh_m"]),
                        "temperature_2m": float(meteo.get("temperature_2m", 26.0)),
                        "relative_humidity_2m": float(meteo.get("relative_humidity_2m", 60.0)),
                        "precipitation": 0.0,
                        "c_regional_pred": c_reg_live,
                    }
                    return self._attribute_from_window(
                        ctx, lat, lon, win_df, live_meteo, target_ts, "live", t0
                    )

        target_ts = ctx.resolve_timestamp(timestamp_utc)
        ts_idx = ctx.available_timestamps.index(target_ts)
        start_idx = max(0, ts_idx - 22)
        win_ts = ctx.available_timestamps[start_idx : ts_idx + 1 : 2]
        if target_ts not in win_ts:
            win_ts = [*win_ts[:-1], target_ts] if win_ts else [target_ts]

        win_df = ctx.recent_panel[ctx.recent_panel["timestamp_utc"].isin(win_ts)]
        meteo_row = win_df[win_df["timestamp_utc"] == target_ts].iloc[0]
        return self._attribute_from_window(
            ctx, lat, lon, win_df, meteo_row, target_ts, "historical_cached", t0
        )

    def simulate(
        self,
        lat: float,
        lon: float,
        multipliers: dict[str, float],
        city: str | None = None,
        timestamp_utc: str | None = None,
    ) -> dict[str, Any]:
        """Run Stage 4 surrogate policy sliders + propagated Stage 3 covariance error bands."""
        t0 = time.perf_counter()
        ctx = self.get_city_context(city)
        ts_req = timestamp_utc or pd.Timestamp(ctx.available_timestamps[-1]).isoformat()
        cached_cov = self._get_cov_cache(ctx.cfg.ue_slug, lat, lon, ts_req)

        if cached_cov is not None:
            cov_alpha, d_query_12, c_reg_prior, _meteo_dict, baseline_ug, shap_drivers = cached_cov
            target_ts = (
                pd.to_datetime(ts_req, utc=True)
                if timestamp_utc
                else pd.Timestamp(ctx.available_timestamps[-1])
            )
        else:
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
            )

        scenario = simulate_policy_scenario(baseline_ug, multipliers)

        # Propagate Stage 3 Laplace posterior covariance scaled by user policy sliders
        scaled_d_12 = d_query_12.copy()
        for grp, idxs in _GROUP_TO_UE_INDICES.items():
            mult = float(min(max(multipliers.get(grp, 1.0), 0.0), 2.0))
            for idx in idxs:
                scaled_d_12[idx] *= mult
        reg_mult = float(min(max(multipliers.get("regional", 1.0), 0.0), 2.0))

        error_bands = compute_sankey_error_bands(
            scenario.simulated_sectors_ug,
            cov_alpha=cov_alpha,
            sector_d_12=scaled_d_12,
            c_regional_prior=c_reg_prior * reg_mult,
        )
        sankey_nodes, sankey_links = ctx.build_sankey(
            scenario.simulated_sectors_ug, error_bands, shap_drivers
        )

        return {
            "city": ctx.cfg.city_name,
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

    def health(self, city: str | None = None) -> dict[str, Any]:
        """Return city health telemetry, trained city roster, timestamps, and map layers."""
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

        return {
            "status": "ok",
            "city": ctx.cfg.city_name,
            "center_lat": ctx.cfg.center_lat,
            "center_lon": ctx.cfg.center_lon,
            "grid_cells": len(ctx.grid_heatmap),
            "station_count": len(ctx.latest_stations),
            "repaired_fraction": round(ctx.repaired_fraction, 4),
            "data_freshness_utc": pd.Timestamp(ctx.available_timestamps[-1]).isoformat(),
            "configured_cities": [c.city_name for c in CITY_REGISTRY.values()],
            "trained_cities": list_trained_cities(),
            "available_timestamps": [pd.Timestamp(t).isoformat() for t in ctx.available_timestamps[-72:]],
            "live_cache_enabled": True,
            "artifacts_loaded": {
                "airshed_grid": not ctx.grid_df.empty,
                "stage3_params": ctx.has_stage3,
                "stage4_surrogate": ctx.surrogate is not None,
                "stage5_shap": ctx.shap_explainer is not None,
            },
            "grid_heatmap": ctx.grid_heatmap[["midlong", "midlat", "pm2_5_tpy"]].to_dict(orient="records"),
            "stations": ctx.latest_stations,
            "point_sources": pts,
            "firms_fires": fires,
        }

    def _get_india_static_priors(self) -> dict[str, list[dict[str, Any]]]:
        if self._india_priors is not None:
            return self._india_priors

        pts_list: list[dict[str, Any]] = []
        ct_path = ROOT_DIR / "data" / "raw" / "climate_trace" / "ind_pm2_5_source.csv"
        if ct_path.exists():
            ct_df = load_climate_trace_sources(csv_path=ct_path, clip_to_city_ring=False)
            pt_sub = ct_df[ct_df["sourceType"] == "point-source"].head(260)
            pts_list = pt_sub[
                ["id", "name", "sector", "subsector", "longitude", "latitude", "emissions_tpy"]
            ].to_dict(orient="records")

        fires_list: list[dict[str, Any]] = []
        firms_dir = ROOT_DIR / "data" / "raw" / "firms_sat"
        if firms_dir.exists():
            f_df = load_firms_fires(firms_dir=firms_dir, clip_to_city_ring=False)
            if not f_df.empty:
                in_india = f_df["longitude"].between(68.0, 97.5) & f_df["latitude"].between(6.5, 37.5)
                f_sub = f_df[in_india].sort_values("frp", ascending=False).head(350)
                fires_list = f_sub[["latitude", "longitude", "frp", "acq_date"]].to_dict(orient="records")

        self._india_priors = {"point_sources": pts_list, "firms_fires": fires_list}
        return self._india_priors

    async def india_overview(self, force_refresh: bool = False) -> dict[str, Any]:
        """Return All-India live CPCB stations (~569), Climate TRACE sources, and FIRMS fires."""
        raw_stations: list[dict[str, Any]] = []
        if not force_refresh:
            cached = self._ttl_cache.get("cpcb_live:all_india")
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
                    self._ttl_cache.set("cpcb_live:all_india", raw_stations)

        stations_out: list[dict[str, Any]] = []
        distinct_cities: set[str] = set()
        timestamps: list[str] = []

        for s in raw_stations:
            lat = s.get("latitude")
            lon = s.get("longitude")
            if lat is None or lon is None:
                continue
            lat_f, lon_f = float(lat), float(lon)
            if not (6.5 <= lat_f <= 37.5 and 68.0 <= lon_f <= 97.5):
                continue

            city_name = str(s.get("city") or "").strip()
            if city_name:
                distinct_cities.add(city_name)
            if s.get("timestamp_utc"):
                timestamps.append(str(s["timestamp_utc"]))

            pm25 = s.get("pm2_5")
            pm10 = s.get("pm10")
            est_pm = (
                float(pm25)
                if pm25 is not None and np.isfinite(float(pm25))
                else (float(pm10) * 0.45 if pm10 is not None and np.isfinite(float(pm10)) else None)
            )
            aqi, aqi_cat = compute_cpcb_pm25_aqi(est_pm) if est_pm is not None else (None, "No Data")
            stations_out.append(
                {
                    "station_id": s.get("station_id"),
                    "station_name": s.get("station_name"),
                    "city": city_name,
                    "state": s.get("state"),
                    "latitude": round(lat_f, 5),
                    "longitude": round(lon_f, 5),
                    "pm2_5": round(float(pm25), 1) if pm25 is not None else None,
                    "pm10": round(float(pm10), 1) if pm10 is not None else None,
                    "no2": round(float(s["no2"]), 1) if s.get("no2") is not None else None,
                    "so2": round(float(s["so2"]), 1) if s.get("so2") is not None else None,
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
                if cfg.cpcb_city_query in st["city"].lower() and st["pm2_5"] is not None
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

        static_priors = self._get_india_static_priors()
        return {
            "status": "ok",
            "api_key_required": False,
            "source_note": (
                "Zero API keys required: CPCB All-India Live RSS (~569 stations) + "
                "Climate TRACE India + NASA FIRMS VIIRS 7d + Open-Meteo"
            ),
            "total_stations": len(stations_out),
            "total_cities": len(distinct_cities),
            "data_freshness_utc": max(timestamps) if timestamps else None,
            "cities": cities_summary,
            "stations": stations_out,
            "point_sources": static_priors["point_sources"],
            "firms_fires": static_priors["firms_fires"],
        }
