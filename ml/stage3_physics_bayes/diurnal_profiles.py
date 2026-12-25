"""Diurnal (local solar time) and weekday/weekend sector activity multipliers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.ingestion.load_priors import SECTORS

# 24-hour relative activity shapes (IST local hour 0..23) per UrbanEmissions sector.
# Every profile is normalized over the 168-hour week to exact mean = 1.0.
_HOURLY_RAW: dict[str, list[float]] = {
    "road": [
        0.30, 0.22, 0.18, 0.18, 0.25, 0.45, 0.85, 1.35, 1.75, 1.85, 1.50, 1.25,
        1.15, 1.10, 1.12, 1.20, 1.40, 1.75, 1.95, 1.85, 1.45, 1.05, 0.65, 0.45,
    ],
    "dust": [
        0.25, 0.20, 0.18, 0.18, 0.25, 0.50, 0.90, 1.35, 1.65, 1.75, 1.60, 1.45,
        1.35, 1.30, 1.32, 1.38, 1.45, 1.60, 1.65, 1.40, 1.05, 0.70, 0.45, 0.32,
    ],
    "const": [
        0.20, 0.18, 0.18, 0.18, 0.22, 0.40, 0.80, 1.30, 1.65, 1.80, 1.85, 1.80,
        1.55, 1.50, 1.65, 1.75, 1.65, 1.35, 0.95, 0.65, 0.45, 0.35, 0.28, 0.22,
    ],
    "cook": [
        0.20, 0.15, 0.15, 0.18, 0.35, 0.90, 1.75, 2.15, 1.85, 1.15, 0.75, 0.85,
        1.05, 0.85, 0.55, 0.50, 0.75, 1.35, 2.05, 2.25, 1.85, 1.15, 0.55, 0.30,
    ],
    "waste": [
        0.45, 0.35, 0.30, 0.35, 0.65, 1.45, 1.95, 1.65, 1.10, 0.80, 0.65, 0.60,
        0.60, 0.60, 0.65, 0.75, 1.00, 1.45, 1.90, 1.85, 1.45, 1.05, 0.80, 0.60,
    ],
    "dgset": [
        0.55, 0.45, 0.40, 0.40, 0.45, 0.60, 0.80, 1.05, 1.25, 1.40, 1.45, 1.40,
        1.35, 1.35, 1.40, 1.40, 1.35, 1.45, 1.65, 1.60, 1.35, 1.05, 0.80, 0.65,
    ],
    "indlight": [
        0.60, 0.55, 0.55, 0.55, 0.60, 0.75, 0.95, 1.20, 1.40, 1.50, 1.50, 1.45,
        1.35, 1.35, 1.40, 1.40, 1.35, 1.25, 1.10, 0.95, 0.85, 0.75, 0.68, 0.62,
    ],
    "indheavy": [
        0.92, 0.90, 0.90, 0.90, 0.92, 0.96, 1.00, 1.05, 1.08, 1.10, 1.10, 1.08,
        1.05, 1.05, 1.06, 1.06, 1.05, 1.04, 1.02, 1.00, 0.98, 0.96, 0.94, 0.92,
    ],
    "bricks": [
        0.85, 0.82, 0.80, 0.80, 0.85, 0.95, 1.05, 1.15, 1.20, 1.20, 1.18, 1.15,
        1.10, 1.10, 1.12, 1.12, 1.10, 1.08, 1.05, 1.00, 0.95, 0.92, 0.88, 0.85,
    ],
    "heat": [
        1.30, 1.25, 1.20, 1.25, 1.40, 1.55, 1.45, 1.10, 0.75, 0.55, 0.45, 0.40,
        0.40, 0.40, 0.45, 0.55, 0.75, 1.05, 1.35, 1.50, 1.55, 1.50, 1.45, 1.35,
    ],
    "airport": [
        0.70, 0.60, 0.55, 0.60, 0.80, 1.10, 1.35, 1.40, 1.30, 1.20, 1.10, 1.05,
        1.00, 1.00, 1.05, 1.10, 1.15, 1.25, 1.30, 1.25, 1.15, 1.05, 0.90, 0.80,
    ],
    "light": [
        0.65, 0.60, 0.60, 0.60, 0.65, 0.80, 1.00, 1.20, 1.35, 1.40, 1.40, 1.35,
        1.30, 1.30, 1.32, 1.35, 1.30, 1.25, 1.15, 1.05, 0.95, 0.85, 0.75, 0.70,
    ],
}

_WEEKEND_SCALE: dict[str, float] = {
    "road": 0.86,
    "dust": 0.88,
    "const": 0.80,
    "cook": 1.04,
    "waste": 1.02,
    "dgset": 0.82,
    "indlight": 0.85,
    "indheavy": 0.96,
    "bricks": 0.95,
    "heat": 1.02,
    "airport": 1.02,
    "light": 0.88,
}


def _build_weekly_table() -> dict[str, np.ndarray]:
    """Build normalized (7, 24) multiplier table per sector with weekly mean == 1.0."""
    table: dict[str, np.ndarray] = {}
    for sector in SECTORS:
        base_24 = np.asarray(_HOURLY_RAW[sector], dtype=np.float64)
        wknd_factor = _WEEKEND_SCALE[sector]
        mat = np.empty((7, 24), dtype=np.float64)
        for dow in range(7):
            mat[dow] = base_24 * (wknd_factor if dow >= 5 else 1.0)
        mat /= float(np.mean(mat))
        table[sector] = mat
    return table


_WEEKLY_TABLE = _build_weekly_table()


def get_sector_diurnal_factors(
    timestamps_utc: pd.DatetimeIndex | pd.Series | pd.Timestamp,
    sectors: tuple[str, ...] = SECTORS,
    utc_offset_hours: float = 5.5,
) -> np.ndarray:
    """Return diurnal+weekday activity factors of shape ``(T, len(sectors))`` in local time."""
    if isinstance(timestamps_utc, pd.Timestamp):
        ts_idx = pd.DatetimeIndex([timestamps_utc])
    else:
        ts_idx = pd.DatetimeIndex(pd.to_datetime(timestamps_utc, utc=True))
    if ts_idx.tz is None:
        ts_idx = ts_idx.tz_localize("UTC")

    local_ts = ts_idx + pd.Timedelta(hours=utc_offset_hours)
    hours = local_ts.hour.to_numpy(dtype=np.int64)
    dows = local_ts.day_of_week.to_numpy(dtype=np.int64)

    out = np.empty((len(ts_idx), len(sectors)), dtype=np.float64)
    for k, sec in enumerate(sectors):
        out[:, k] = _WEEKLY_TABLE[sec][dows, hours]
    return out


def compute_solar_elevation_sin(
    timestamps_utc: pd.DatetimeIndex | pd.Series | pd.Timestamp,
    lat: float,
    lon: float,
) -> np.ndarray:
    """Return sin(solar elevation angle) for each UTC timestamp at ``(lat, lon)``."""
    if isinstance(timestamps_utc, pd.Timestamp):
        ts_idx = pd.DatetimeIndex([timestamps_utc])
    else:
        ts_idx = pd.DatetimeIndex(pd.to_datetime(timestamps_utc, utc=True))
    if ts_idx.tz is None:
        ts_idx = ts_idx.tz_localize("UTC")

    doy = ts_idx.day_of_year.to_numpy(dtype=np.float64)
    utc_hour = (
        ts_idx.hour.to_numpy(dtype=np.float64)
        + ts_idx.minute.to_numpy(dtype=np.float64) / 60.0
    )
    decl_rad = np.deg2rad(23.44 * np.sin(2.0 * np.pi * (doy - 81.0) / 365.25))
    solar_time_h = utc_hour + float(lon) / 15.0
    hour_angle_rad = np.deg2rad(15.0 * (solar_time_h - 12.0))
    lat_rad = np.deg2rad(float(lat))
    sin_elev = (
        np.sin(lat_rad) * np.sin(decl_rad)
        + np.cos(lat_rad) * np.cos(decl_rad) * np.cos(hour_angle_rad)
    )
    return np.clip(sin_elev, -1.0, 1.0)
