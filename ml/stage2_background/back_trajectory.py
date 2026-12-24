"""Lightweight 48-hour kinematic upwind back-trajectory & CWT feature builder."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ml.config import AirshedConfig, get_airshed_config
from ml.ingestion.spatial_index import METERS_PER_DEG_LAT


def wind_to_uv(wind_speed_ms: np.ndarray, wind_dir_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert meteorological wind (speed m/s, direction FROM in deg) to (u_east, v_north) m/s."""
    theta = np.deg2rad(np.asarray(wind_dir_deg, dtype=np.float64))
    ws = np.asarray(wind_speed_ms, dtype=np.float64)
    u = -ws * np.sin(theta)
    v = -ws * np.cos(theta)
    return u, v


def compute_back_trajectories(
    u_ms: np.ndarray,
    v_ms: np.ndarray,
    start_lat: float,
    start_lon: float,
    horizon_hours: int = 48,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized kinematic 24-72h upwind back-trajectories for all hourly timestamps.

    Returns ``(traj_lats, traj_lons)`` with shape ``(T, horizon_hours)`` where column
    ``k`` holds the parcel position ``k+1`` hours prior to timestamp ``t``.
    """
    u = np.nan_to_num(np.asarray(u_ms, dtype=np.float64), nan=0.0)
    v = np.nan_to_num(np.asarray(v_ms, dtype=np.float64), nan=0.0)
    t_len = len(u)

    km_per_deg_lat = METERS_PER_DEG_LAT / 1000.0
    km_per_deg_lon = km_per_deg_lat * math.cos(math.radians(start_lat))

    traj_lats = np.empty((t_len, horizon_hours), dtype=np.float32)
    traj_lons = np.empty((t_len, horizon_hours), dtype=np.float32)

    cur_lat = np.full(t_len, start_lat, dtype=np.float64)
    cur_lon = np.full(t_len, start_lon, dtype=np.float64)

    for k in range(horizon_hours):
        # Step backward 1 hour from t-k using wind at t-k (clamped at index 0)
        idx = np.maximum(np.arange(t_len) - k, 0)
        dlat = -(v[idx] * 3.6) / km_per_deg_lat
        dlon = -(u[idx] * 3.6) / max(km_per_deg_lon, 1e-6)
        cur_lat = cur_lat + dlat
        cur_lon = cur_lon + dlon
        traj_lats[:, k] = cur_lat.astype(np.float32)
        traj_lons[:, k] = cur_lon.astype(np.float32)

    return traj_lats, traj_lons


class CWTGrid:
    """Concentration-Weighted Trajectory (CWT) 0.25 deg regional field fit strictly on train data."""

    def __init__(
        self,
        center_lat: float,
        center_lon: float,
        half_span_deg: float = 5.0,
        cell_deg: float = 0.25,
    ) -> None:
        self.lat_min = center_lat - half_span_deg
        self.lat_max = center_lat + half_span_deg
        self.lon_min = center_lon - half_span_deg
        self.lon_max = center_lon + half_span_deg
        self.cell_deg = cell_deg
        self.n_lat = round((self.lat_max - self.lat_min) / cell_deg)
        self.n_lon = round((self.lon_max - self.lon_min) / cell_deg)
        self.cwt_grid = np.zeros((self.n_lat, self.n_lon), dtype=np.float64)
        self.global_mean = 25.0

    def _to_indices(self, lats: np.ndarray, lons: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        iy = np.floor((lats - self.lat_min) / self.cell_deg).astype(np.int32)
        ix = np.floor((lons - self.lon_min) / self.cell_deg).astype(np.int32)
        valid = (iy >= 0) & (iy < self.n_lat) & (ix >= 0) & (ix < self.n_lon)
        return iy, ix, valid

    def fit(self, traj_lats: np.ndarray, traj_lons: np.ndarray, conc: np.ndarray) -> CWTGrid:
        """Estimate concentration-weighted trajectory field from training hours only."""
        valid_c = np.isfinite(conc) & (conc > 0)
        tl = traj_lats[valid_c]
        tn = traj_lons[valid_c]
        c_vals = np.asarray(conc[valid_c], dtype=np.float64)
        self.global_mean = float(np.mean(c_vals)) if len(c_vals) else 25.0

        iy, ix, in_bounds = self._to_indices(tl, tn)
        num = np.zeros((self.n_lat, self.n_lon), dtype=np.float64)
        den = np.zeros((self.n_lat, self.n_lon), dtype=np.float64)

        # Accumulate residence counts and concentration sums across trajectory endpoints
        flat_idx = (iy * self.n_lon + ix)[in_bounds]
        c_rep = np.broadcast_to(c_vals[:, None], tl.shape)[in_bounds]
        np.add.at(num.ravel(), flat_idx, c_rep)
        np.add.at(den.ravel(), flat_idx, 1.0)

        # Seibert (1994) low-count smoothing shrinkage toward global_mean
        avg_hits = float(np.mean(den[den > 0])) if np.any(den > 0) else 1.0
        weight = np.where(
            den >= 3.0 * avg_hits,
            1.0,
            np.where(den >= 1.5 * avg_hits, 0.7, np.where(den >= 0.5 * avg_hits, 0.42, 0.15)),
        )
        raw_cwt = np.divide(num, np.maximum(den, 1.0), out=np.full_like(num, self.global_mean), where=den > 0)
        self.cwt_grid = np.where(den > 0, weight * raw_cwt + (1.0 - weight) * self.global_mean, self.global_mean)
        return self

    def transform(self, traj_lats: np.ndarray, traj_lons: np.ndarray) -> pd.DataFrame:
        """Compute trajectory CWT summary statistics for arbitrary hours."""
        iy, ix, in_bounds = self._to_indices(traj_lats, traj_lons)
        iy_c = np.clip(iy, 0, self.n_lat - 1)
        ix_c = np.clip(ix, 0, self.n_lon - 1)
        vals = np.where(in_bounds, self.cwt_grid[iy_c, ix_c], self.global_mean)
        return pd.DataFrame(
            {
                "cwt_mean_48h": np.mean(vals, axis=1),
                "cwt_recent_12h": np.mean(vals[:, :12], axis=1),
                "cwt_max_48h": np.max(vals, axis=1),
                "cwt_in_domain_frac": np.mean(in_bounds, axis=1),
            }
        )


def build_trajectory_features(
    hourly_meteo: pd.DataFrame,
    point_sources: pd.DataFrame | None = None,
    city: str | None = None,
    horizon_hours: int = 48,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Build 48h kinematic trajectory summary features + upwind point-source exposure."""
    cfg: AirshedConfig = get_airshed_config(city)
    df = hourly_meteo.sort_values("timestamp_utc").reset_index(drop=True)
    u, v = wind_to_uv(
        df["wind_speed_10m"].to_numpy(dtype=np.float64),
        df["wind_direction_10m"].to_numpy(dtype=np.float64),
    )
    traj_lats, traj_lons = compute_back_trajectories(
        u, v, start_lat=cfg.center_lat, start_lon=cfg.center_lon, horizon_hours=horizon_hours
    )

    km_per_deg_lat = METERS_PER_DEG_LAT / 1000.0
    km_per_deg_lon = km_per_deg_lat * math.cos(math.radians(cfg.center_lat))
    dx_48 = (traj_lons[:, -1] - cfg.center_lon) * km_per_deg_lon
    dy_48 = (traj_lats[:, -1] - cfg.center_lat) * km_per_deg_lat
    dist_48_km = np.hypot(dx_48, dy_48)
    bearing_48_rad = np.arctan2(dx_48, dy_48)

    # Exposure to upwind regional Climate TRACE point sources along the 48h trajectory
    pt_exposure = np.zeros(len(df), dtype=np.float64)
    if point_sources is not None and not point_sources.empty:
        pts = point_sources[point_sources["sourceType"] == "point-source"]
        if not pts.empty:
            pt_lat = pts["latitude"].to_numpy(dtype=np.float64)
            pt_lon = pts["longitude"].to_numpy(dtype=np.float64)
            pt_q = pts["emissions_tpy"].to_numpy(dtype=np.float64)
            # Sample every 4h along trajectory to stay sub-50ms on CPU
            sub_lat = traj_lats[:, ::4][:, :, None]
            sub_lon = traj_lons[:, ::4][:, :, None]
            d2_km = ((sub_lat - pt_lat[None, None, :]) * km_per_deg_lat) ** 2 + (
                (sub_lon - pt_lon[None, None, :]) * km_per_deg_lon
            ) ** 2
            # Gaussian kernel with sigma=25 km along trajectory
            kernel = np.exp(-d2_km / (2.0 * 25.0**2)).mean(axis=1)
            pt_exposure = kernel @ np.log1p(pt_q)

    # Rolling trajectory-experienced meteorology
    s_rain = pd.Series(df["precipitation"].fillna(0.0).to_numpy())
    s_pblh = pd.Series(df["pblh_filled"].fillna(600.0).to_numpy())
    s_ws = pd.Series(df["wind_speed_10m"].fillna(1.5).to_numpy())

    feat = pd.DataFrame(
        {
            "timestamp_utc": df["timestamp_utc"],
            "u_wind": u,
            "v_wind": v,
            "traj_dist_48h_km": dist_48_km,
            "traj_bearing_sin": np.sin(bearing_48_rad),
            "traj_bearing_cos": np.cos(bearing_48_rad),
            "traj_rain_48h": s_rain.rolling(horizon_hours, min_periods=1).sum().to_numpy(),
            "traj_rain_12h": s_rain.rolling(12, min_periods=1).sum().to_numpy(),
            "traj_pblh_mean_24h": s_pblh.rolling(24, min_periods=1).mean().to_numpy(),
            "traj_ws_mean_24h": s_ws.rolling(24, min_periods=1).mean().to_numpy(),
            "upwind_point_source_score": pt_exposure,
        }
    )
    return feat, traj_lats, traj_lons
