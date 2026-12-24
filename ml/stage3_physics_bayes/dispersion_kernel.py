"""Vectorized Gaussian/advection dispersion kernel and upwind plume GeoJSON builder."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.config import AirshedConfig, get_airshed_config
from ml.ingestion.load_priors import SECTORS
from ml.ingestion.spatial_index import METERS_PER_DEG_LAT, latlon_to_local_km
from ml.stage3_physics_bayes.diurnal_profiles import get_sector_diurnal_factors

ROOT_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

# Map Climate TRACE sector/subsector onto the 12 UrbanEmissions inventory sectors
_CT_TO_UE_SECTOR: dict[str, str] = {
    "power": "indheavy",
    "manufacturing": "indheavy",
    "fossil-fuel-operations": "indheavy",
    "mineral-extraction": "indlight",
    "waste": "waste",
    "transportation": "road",
    "buildings": "cook",
    "agriculture": "waste",
}


class VectorizedDispersionModel:
    """Fast CPU-vectorized Gaussian-advection dispersion kernel over 0.01 deg cells + point sources."""

    def __init__(
        self,
        grid_df: pd.DataFrame,
        point_sources_df: pd.DataFrame | None = None,
        firms_df: pd.DataFrame | None = None,
        city: str | None = None,
        kernel_calibration: float = 0.42,
    ) -> None:
        self.cfg: AirshedConfig = get_airshed_config(city)
        self.sectors = SECTORS
        self.kernel_calibration = float(kernel_calibration)

        # Pivot grid into dense (N_cells, 12) emissions in ug/s
        cell_meta = (
            grid_df[["grid_id", "midlat", "midlong"]]
            .drop_duplicates("grid_id")
            .sort_values("grid_id")
            .reset_index(drop=True)
        )
        piv_q = (
            grid_df.pivot_table(
                index="grid_id",
                columns="sector",
                values="pm2_5_ug_s",
                aggfunc="sum",
                fill_value=0.0,
            )
            .reindex(index=cell_meta["grid_id"], columns=self.sectors, fill_value=0.0)
        )

        cx_km, cy_km = latlon_to_local_km(
            cell_meta["midlat"].to_numpy(dtype=np.float64),
            cell_meta["midlong"].to_numpy(dtype=np.float64),
            ref_lat=self.cfg.center_lat,
            ref_lon=self.cfg.center_lon,
        )
        src_x_m = cx_km * 1000.0
        src_y_m = cy_km * 1000.0
        src_q = piv_q.to_numpy(dtype=np.float64)
        is_point = np.zeros(len(src_x_m), dtype=bool)

        # Append Climate TRACE point sources outside/inside grid (deduplicating overlap softly via point weight)
        if point_sources_df is not None and not point_sources_df.empty:
            pts = point_sources_df[point_sources_df["sourceType"] == "point-source"].copy()
            if not pts.empty:
                px_km, py_km = latlon_to_local_km(
                    pts["latitude"].to_numpy(dtype=np.float64),
                    pts["longitude"].to_numpy(dtype=np.float64),
                    ref_lat=self.cfg.center_lat,
                    ref_lon=self.cfg.center_lon,
                )
                pt_q = np.zeros((len(pts), len(self.sectors)), dtype=np.float64)
                sec_idx = {s: i for i, s in enumerate(self.sectors)}
                for row_i, (_, row) in enumerate(pts.iterrows()):
                    ue_sec = _CT_TO_UE_SECTOR.get(str(row["sector"]), "indheavy")
                    # Weight distant point sources cleanly without double-counting inner urban grid
                    weight = 0.25 if bool(row.get("in_city_grid", False)) else 0.85
                    pt_q[row_i, sec_idx[ue_sec]] = float(row["emissions_ug_s"]) * weight
                src_x_m = np.concatenate([src_x_m, px_km * 1000.0])
                src_y_m = np.concatenate([src_y_m, py_km * 1000.0])
                src_q = np.vstack([src_q, pt_q])
                is_point = np.concatenate([is_point, np.ones(len(pts), dtype=bool)])

        # Append recent active FIRMS fire hotspots mapped to open burning ("waste")
        if firms_df is not None and not firms_df.empty:
            fx_km, fy_km = latlon_to_local_km(
                firms_df["latitude"].to_numpy(dtype=np.float64),
                firms_df["longitude"].to_numpy(dtype=np.float64),
                ref_lat=self.cfg.center_lat,
                ref_lon=self.cfg.center_lon,
            )
            fire_q = np.zeros((len(firms_df), len(self.sectors)), dtype=np.float64)
            waste_col = self.sectors.index("waste")
            # Typical biomass burning PM2.5 emission factor ~200 g/s per GW (~2.0e5 ug/s per MW FRP),
            # amortized over the 7-day NRT window (~1/7 instantaneous active weight)
            frp = np.maximum(pd.to_numeric(firms_df["frp"], errors="coerce").fillna(5.0).to_numpy(), 1.0)
            fire_q[:, waste_col] = frp * 2.0e5 / 7.0
            src_x_m = np.concatenate([src_x_m, fx_km * 1000.0])
            src_y_m = np.concatenate([src_y_m, fy_km * 1000.0])
            src_q = np.vstack([src_q, fire_q])
            is_point = np.concatenate([is_point, np.ones(len(firms_df), dtype=bool)])

        self.src_x_m = src_x_m
        self.src_y_m = src_y_m
        self.src_q_ug_s = src_q
        self.is_point = is_point

    @classmethod
    def from_processed_dir(
        cls,
        processed_dir: Path = PROCESSED_DIR,
        city: str | None = None,
        kernel_calibration: float = 0.42,
    ) -> VectorizedDispersionModel:
        grid_df = pd.read_parquet(processed_dir / "airshed_grid.parquet")
        pts_path = processed_dir / "point_sources.parquet"
        firms_path = processed_dir / "firms_fires.parquet"
        pts_df = pd.read_parquet(pts_path) if pts_path.exists() else None
        firms_df = pd.read_parquet(firms_path) if firms_path.exists() else None
        return cls(
            grid_df=grid_df,
            point_sources_df=pts_df,
            firms_df=firms_df,
            city=city,
            kernel_calibration=kernel_calibration,
        )

    def transfer_matrix(
        self,
        receptor_lats: np.ndarray | list[float],
        receptor_lons: np.ndarray | list[float],
        u_ms: float,
        v_ms: float,
        pblh_m: float,
        timestamp_utc: pd.Timestamp | str | None = None,
    ) -> np.ndarray:
        """Compute sector concentration matrix D of shape ``(N_receptors, 12)`` in ug/m^3.

        Each entry D[r, k] is the forward-modeled PM2.5 contribution at receptor ``r``
        from sector ``k`` assuming unit prior multiplier ``alpha_k = 1.0``.
        """
        rx_km, ry_km = latlon_to_local_km(
            np.asarray(receptor_lats, dtype=np.float64),
            np.asarray(receptor_lons, dtype=np.float64),
            ref_lat=self.cfg.center_lat,
            ref_lon=self.cfg.center_lon,
        )
        rx_m = rx_km * 1000.0
        ry_m = ry_km * 1000.0

        wind_spd = float(math.hypot(u_ms, v_ms))
        u_eff = max(wind_spd, 0.9)
        h_pbl = float(np.clip(pblh_m if np.isfinite(pblh_m) else 550.0, 90.0, 2400.0))

        # Wind unit vector (direction pollutant blows TOWARD)
        if wind_spd > 0.15:
            ux = u_ms / wind_spd
            uy = v_ms / wind_spd
        else:
            ux, uy = 1.0, 0.0

        # Vector from source i -> receptor r: dx = rx - sx, dy = ry - sy
        dx = rx_m[:, None] - self.src_x_m[None, :]
        dy = ry_m[:, None] - self.src_y_m[None, :]

        # Along-wind positive when source is UPWIND of receptor
        along = dx * ux + dy * uy
        cross = -dx * uy + dy * ux

        # Allow small overlap (-650 m) for receptor's own 1 km grid cell
        upwind_mask = along >= -650.0
        x_pos = np.maximum(along, 0.0)

        # Urban Gaussian plume sigma_y and mixed-layer vertical dilution H_mix
        sigma_y = np.hypot(550.0, 0.12 * x_pos)
        sigma_z = np.hypot(35.0, 0.08 * x_pos)
        h_mix = np.clip(np.minimum(h_pbl, 1.35 * sigma_z), 40.0, h_pbl)

        denom = math.sqrt(2.0 * math.pi) * sigma_y * u_eff * h_mix
        gauss_cross = np.exp(-0.5 * (cross / sigma_y) ** 2)
        decay = np.exp(-x_pos / 85_000.0)
        adv_kernel = np.where(upwind_mask, (gauss_cross * decay) / denom, 0.0)

        # Add calm/sub-grid turbulent meandering puff for very low wind speeds
        calm_weight = float(np.clip((1.6 - wind_spd) / 1.6, 0.08, 0.55))
        r2 = dx * dx + dy * dy
        puff_sigma = 1400.0
        puff_kernel = calm_weight * np.exp(-0.5 * r2 / (puff_sigma**2)) / (
            math.sqrt(2.0 * math.pi) * puff_sigma * u_eff * max(60.0, 0.45 * h_pbl)
        )

        # Convert g/m^3 -> ug/m^3 already accounted for since src_q is in ug/s and dims in meters
        kernel = (adv_kernel + puff_kernel) * self.kernel_calibration  # (N_receptors, N_sources)
        conc_raw = kernel @ self.src_q_ug_s  # (N_receptors, 12) in ug/m^3

        if timestamp_utc is not None:
            ts = pd.Timestamp(timestamp_utc)
            if ts.tzinfo is None:
                ts = ts.tz_localize("UTC")
            diurnal = get_sector_diurnal_factors(ts, sectors=self.sectors)[0]  # (12,)
            conc_raw = conc_raw * diurnal[None, :]

        return conc_raw


def build_upwind_plume_geojson(
    lat: float,
    lon: float,
    u_ms: float,
    v_ms: float,
    pblh_m: float = 500.0,
    half_angle_deg: float = 24.0,
    n_arc_points: int = 15,
) -> dict[str, Any]:
    """Construct an EPSG:4326 upwind wedge polygon GeoJSON around (lat, lon)."""
    wind_spd = float(math.hypot(u_ms, v_ms))
    # Upwind fetch distance scales with wind speed (~3h transport, bounded 8..45 km)
    fetch_km = float(np.clip(max(wind_spd * 3.6 * 3.0, 8.0), 8.0, 45.0))
    # Upwind azimuth vector points OPPOSITE to (u_ms, v_ms)
    if wind_spd > 0.15:
        base_angle = math.atan2(-v_ms, -u_ms)
    else:
        base_angle = math.pi / 2.0

    km_per_deg_lat = METERS_PER_DEG_LAT / 1000.0
    km_per_deg_lon = km_per_deg_lat * math.cos(math.radians(lat))

    half_rad = math.radians(half_angle_deg)
    angles = np.linspace(base_angle - half_rad, base_angle + half_rad, n_arc_points)
    ring: list[list[float]] = [[round(lon, 6), round(lat, 6)]]
    for ang in angles:
        d_lon = (fetch_km * math.cos(float(ang))) / max(km_per_deg_lon, 1e-6)
        d_lat = (fetch_km * math.sin(float(ang))) / km_per_deg_lat
        ring.append([round(lon + d_lon, 6), round(lat + d_lat, 6)])
    ring.append([round(lon, 6), round(lat, 6)])

    return {
        "type": "Feature",
        "properties": {
            "fetch_km": round(fetch_km, 2),
            "wind_speed_ms": round(wind_spd, 2),
            "pblh_m": round(float(pblh_m), 1),
            "half_angle_deg": half_angle_deg,
        },
        "geometry": {
            "type": "Polygon",
            "coordinates": [ring],
        },
    }
