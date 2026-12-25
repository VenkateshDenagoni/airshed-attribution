"""Async live data ingestion with SQLite TTL caching for all-India CPCB, Open-Meteo, and FIRMS."""

from __future__ import annotations

import functools
import io
import json
import os
import sqlite3
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from ml.config import ROOT_DIR, get_airshed_config
from ml.ingestion.spatial_index import bbox_mask

INDIA_BOUNDARY_PATH = ROOT_DIR / "frontend" / "src" / "data" / "indiaBoundary.json"


@functools.lru_cache(maxsize=1)
def _load_india_polygon():
    if not INDIA_BOUNDARY_PATH.exists():
        return None
    raw = json.loads(INDIA_BOUNDARY_PATH.read_text(encoding="utf-8"))
    # Tiny 0.01 deg buffer preserves border/coastal detections while excluding neighboring countries
    return shape(raw["geometry"]).buffer(0.01)


def filter_df_inside_india(
    df: pd.DataFrame,
    lon_col: str = "longitude",
    lat_col: str = "latitude",
) -> pd.DataFrame:
    """Filter point rows strictly inside India's composite boundary polygon."""
    if df.empty or lon_col not in df.columns or lat_col not in df.columns:
        return df
    lons = pd.to_numeric(df[lon_col], errors="coerce").to_numpy(dtype=np.float64)
    lats = pd.to_numeric(df[lat_col], errors="coerce").to_numpy(dtype=np.float64)
    bbox_ok = np.isfinite(lons) & np.isfinite(lats) & (lons >= 68.0) & (lons <= 97.5) & (lats >= 6.5) & (lats <= 37.5)
    geom = _load_india_polygon()
    if geom is None:
        return df[bbox_ok].copy()
    mask = bbox_ok.copy()
    if np.any(bbox_ok):
        mask[bbox_ok] = shapely.contains_xy(geom, lons[bbox_ok], lats[bbox_ok])
    return df[mask].copy()

DEFAULT_CACHE_PATH = ROOT_DIR / "data" / "cache.sqlite"
CPCB_ALL_INDIA_CACHE_KEY = "cpcb_live:all_india:v2"

# Official CPCB National AQI breakpoints: (conc_lo, conc_hi, subindex_lo, subindex_hi)
# Concentrations are in ug/m^3 for all species except CO (mg/m^3).
CPCB_NAQI_BREAKPOINTS: dict[str, tuple[tuple[float, float, int, int], ...]] = {
    "PM2.5": (
        (0.0, 30.0, 0, 50),
        (30.0, 60.0, 51, 100),
        (60.0, 90.0, 101, 200),
        (90.0, 120.0, 201, 300),
        (120.0, 250.0, 301, 400),
        (250.0, 500.0, 401, 500),
    ),
    "PM10": (
        (0.0, 50.0, 0, 50),
        (50.0, 100.0, 51, 100),
        (100.0, 250.0, 101, 200),
        (250.0, 350.0, 201, 300),
        (350.0, 430.0, 301, 400),
        (430.0, 600.0, 401, 500),
    ),
    "NO2": (
        (0.0, 40.0, 0, 50),
        (40.0, 80.0, 51, 100),
        (80.0, 180.0, 101, 200),
        (180.0, 280.0, 201, 300),
        (280.0, 400.0, 301, 400),
        (400.0, 800.0, 401, 500),
    ),
    "SO2": (
        (0.0, 40.0, 0, 50),
        (40.0, 80.0, 51, 100),
        (80.0, 380.0, 101, 200),
        (380.0, 800.0, 201, 300),
        (800.0, 1600.0, 301, 400),
        (1600.0, 2100.0, 401, 500),
    ),
    "CO": (
        (0.0, 1.0, 0, 50),
        (1.0, 2.0, 51, 100),
        (2.0, 10.0, 101, 200),
        (10.0, 17.0, 201, 300),
        (17.0, 34.0, 301, 400),
        (34.0, 46.0, 401, 500),
    ),
    "OZONE": (
        (0.0, 50.0, 0, 50),
        (50.0, 100.0, 51, 100),
        (100.0, 168.0, 101, 200),
        (168.0, 208.0, 201, 300),
        (208.0, 748.0, 301, 400),
        (748.0, 1000.0, 401, 500),
    ),
    "NH3": (
        (0.0, 200.0, 0, 50),
        (200.0, 400.0, 51, 100),
        (400.0, 800.0, 101, 200),
        (800.0, 1200.0, 201, 300),
        (1200.0, 1800.0, 301, 400),
        (1800.0, 2400.0, 401, 500),
    ),
}

_POLLUTANT_ALIASES: dict[str, str] = {
    "PM2.5": "PM2.5",
    "PM2_5": "PM2.5",
    "PM25": "PM2.5",
    "PM10": "PM10",
    "NO2": "NO2",
    "SO2": "SO2",
    "CO": "CO",
    "O3": "OZONE",
    "OZONE": "OZONE",
    "NH3": "NH3",
}


def cpcb_subindex_to_conc(pollutant: str, subindex: float) -> float:
    """Invert a CPCB IND-AQI sub-index [0..500+] to physical concentration (ug/m^3 or mg/m^3 CO)."""
    key = _POLLUTANT_ALIASES.get(str(pollutant).strip().upper(), "")
    table = CPCB_NAQI_BREAKPOINTS.get(key)
    idx = float(subindex)
    if table is None or idx <= 0.0:
        return max(0.0, idx)
    for seg_i, (c_lo, c_hi, i_lo, i_hi) in enumerate(table):
        if seg_i > 0:
            prev_c_hi, _, prev_i_hi = table[seg_i - 1][1], table[seg_i - 1][2], table[seg_i - 1][3]
            if prev_i_hi < idx < i_lo:
                return float(prev_c_hi)
        if idx <= i_hi:
            span_i = max(float(i_hi - i_lo), 1e-6)
            return float(c_lo + ((idx - i_lo) / span_i) * (c_hi - c_lo))
    c_lo, c_hi, i_lo, i_hi = table[-1]
    return float(c_lo + ((idx - i_lo) / max(float(i_hi - i_lo), 1e-6)) * (c_hi - c_lo))


def conc_to_cpcb_subindex(pollutant: str, conc: float) -> int:
    """Convert physical concentration (ug/m^3 or mg/m^3 CO) to integer CPCB IND-AQI sub-index."""
    key = _POLLUTANT_ALIASES.get(str(pollutant).strip().upper(), "")
    table = CPCB_NAQI_BREAKPOINTS.get(key)
    c = max(0.0, float(conc))
    if table is None:
        return round(c)
    for c_lo, c_hi, i_lo, i_hi in table:
        if c <= c_hi:
            span_c = max(float(c_hi - c_lo), 1e-6)
            return round(((i_hi - i_lo) / span_c) * (c - c_lo) + i_lo)
    return 500

CPCB_LIVE_URL = "https://airquality.cpcb.gov.in/caaqms/iit_rss_feed_with_coordinates"
OPENMETEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPENMETEO_AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
OPENMETEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FIRMS_PUBLIC_VIIRS_7D_URL = (
    "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-20-viirs-c2/csv/"
    "J1_VIIRS_C2_South_Asia_7d.csv"
)


class SQLiteTTLCache:
    """Simple SQLite key-value JSON cache with configurable TTL (30-60 min default)."""

    def __init__(self, db_path: Path = DEFAULT_CACHE_PATH, default_ttl_minutes: int = 45) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.default_ttl_seconds = default_ttl_minutes * 60
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS api_cache (
                    cache_key TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    fetched_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS live_station_history (
                    station_key TEXT NOT NULL,
                    city TEXT,
                    ts_epoch REAL NOT NULL,
                    timestamp_utc TEXT NOT NULL,
                    pm2_5 REAL,
                    pm10 REAL,
                    no2 REAL,
                    so2 REAL,
                    PRIMARY KEY (station_key, timestamp_utc)
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def record_live_history(self, stations: list[dict[str, Any]], keep_hours: int = 72) -> int:
        """Persist incoming live CPCB station ticks into a rolling SQLite history buffer."""
        now_ts = datetime.now(UTC).timestamp()
        cutoff = now_ts - keep_hours * 3600.0
        rows = []
        for s in stations:
            key = str(s.get("station_id") or s.get("station_name") or "").strip()
            ts_iso = s.get("timestamp_utc")
            if not key or not ts_iso:
                continue
            rows.append(
                (
                    key,
                    str(s.get("city") or ""),
                    now_ts,
                    str(ts_iso),
                    s.get("pm2_5"),
                    s.get("pm10"),
                    s.get("no2"),
                    s.get("so2"),
                )
            )
        if not rows:
            return 0
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO live_station_history
                    (station_key, city, ts_epoch, timestamp_utc, pm2_5, pm10, no2, so2)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(station_key, timestamp_utc) DO UPDATE SET
                    pm2_5 = excluded.pm2_5,
                    pm10 = excluded.pm10,
                    no2 = excluded.no2,
                    so2 = excluded.so2,
                    ts_epoch = excluded.ts_epoch
                """,
                rows,
            )
            conn.execute("DELETE FROM live_station_history WHERE ts_epoch < ?", (cutoff,))
        return len(rows)

    def get_recent_station_history(self, station_keys: list[str], hours: int = 24) -> pd.DataFrame:
        """Return rolling SQLite live history rows for the requested stations."""
        if not station_keys:
            return pd.DataFrame()
        cutoff = datetime.now(UTC).timestamp() - hours * 3600.0
        placeholders = ",".join("?" for _ in station_keys)
        sql = (
            f"SELECT station_key, city, ts_epoch, timestamp_utc, pm2_5, pm10, no2, so2 "
            f"FROM live_station_history WHERE ts_epoch >= ? AND station_key IN ({placeholders}) "
            "ORDER BY timestamp_utc ASC"
        )
        with self._connect() as conn:
            return pd.read_sql_query(sql, conn, params=[cutoff, *station_keys])

    def get_history_snapshot(
        self,
        target_utc: datetime,
        tolerance_minutes: int = 90,
        lookback_hours: int = 72,
    ) -> dict[str, dict[str, Any]]:
        """Return nearest logged CPCB observation per station within ±tolerance_minutes of target_utc."""
        target_epoch = (
            target_utc.replace(tzinfo=UTC) if target_utc.tzinfo is None else target_utc.astimezone(UTC)
        ).timestamp()
        cutoff = datetime.now(UTC).timestamp() - lookback_hours * 3600.0
        tol_sec = tolerance_minutes * 60.0
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT station_key, timestamp_utc, pm2_5, pm10, no2, so2
                FROM live_station_history
                WHERE ts_epoch >= ?
                """,
                (cutoff,),
            ).fetchall()

        best: dict[str, tuple[float, dict[str, Any]]] = {}
        for st_key, ts_str, pm25, pm10, no2, so2 in rows:
            if not ts_str:
                continue
            try:
                obs_epoch = datetime.fromisoformat(str(ts_str)).timestamp()
            except ValueError:
                continue
            diff = abs(obs_epoch - target_epoch)
            if diff > tol_sec:
                continue
            prev = best.get(st_key)
            if prev is None or diff < prev[0]:
                best[st_key] = (
                    diff,
                    {
                        "timestamp_utc": str(ts_str),
                        "pm2_5": pm25,
                        "pm10": pm10,
                        "no2": no2,
                        "so2": so2,
                    },
                )
        return {k: v[1] for k, v in best.items()}

    def get_station_series(
        self,
        station_keys: list[str],
        hours: int = 48,
    ) -> pd.DataFrame:
        """Return deduplicated hourly observation series from SQLite history ordered by timestamp."""
        df = self.get_recent_station_history(station_keys, hours=hours)
        if df.empty:
            return df
        df = df.copy()
        df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True, errors="coerce")
        df = df.dropna(subset=["timestamp_utc"]).sort_values("timestamp_utc")
        return df.drop_duplicates(subset=["station_key", "timestamp_utc"], keep="last").reset_index(drop=True)

    def get(self, key: str, ttl_seconds: int | None = None) -> Any | None:
        ttl = self.default_ttl_seconds if ttl_seconds is None else ttl_seconds
        now_ts = datetime.now(UTC).timestamp()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json, fetched_at FROM api_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return None
        payload_json, fetched_at = row
        if now_ts - float(fetched_at) > ttl:
            return None
        return json.loads(payload_json)

    def set(self, key: str, payload: Any) -> None:
        now_ts = datetime.now(UTC).timestamp()
        serialized = json.dumps(payload)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO api_cache (cache_key, payload_json, fetched_at)
                VALUES (?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    fetched_at = excluded.fetched_at
                """,
                (key, serialized, now_ts),
            )


@retry(
    reraise=True,
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type((httpx.RequestError, httpx.HTTPStatusError)),
)
async def _get_text_with_retry(
    client: httpx.AsyncClient,
    url: str,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> str:
    resp = await client.get(url, params=params, headers=headers, timeout=30.0)
    resp.raise_for_status()
    return resp.text


def _parse_float(value: Any) -> float | None:
    if value is None:
        return None
    s = str(value).strip()
    if not s or s.upper() in {"NA", "NAN", "NULL", "-"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _parse_cpcb_timestamp_utc(ts_str: str | None) -> str | None:
    """Convert CPCB IST string ('DD-MM-YYYY HH:MM:SS') into ISO UTC string."""
    if not ts_str:
        return None
    dt_ist = datetime.strptime(ts_str.strip(), "%d-%m-%Y %H:%M:%S")
    dt_utc = dt_ist.replace(tzinfo=timezone(timedelta(hours=5, minutes=30))).astimezone(UTC)
    return dt_utc.isoformat()


def parse_cpcb_rss_payload(raw: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse CPCB RSS JSON converting IND-AQI sub-indices to physical concentrations.

    CPCB's ``iit_rss_feed_with_coordinates`` reports IND-AQI sub-indices [0..500]
    in ``Hourly_sub_index`` and 24h/8h ``avg``. Prefer ``Hourly_sub_index`` when
    present (falling back to ``avg``) and invert via ``cpcb_subindex_to_conc``.
    """
    stations: list[dict[str, Any]] = []
    for state in raw.get("country", []):
        state_name = state.get("stateId")
        for city_obj in state.get("citiesInState", []):
            city_name = city_obj.get("cityId")
            for st in city_obj.get("stationsInCity", []):
                lat = st.get("latitude")
                lon = st.get("longitude")
                if lat is None or lon is None:
                    continue
                concs: dict[str, float | None] = {}
                pm25_24h_sub: float | None = None
                for p in st.get("pollutants", []):
                    idx_id = str(p.get("indexId") or "").strip().upper()
                    hr_sub = _parse_float(p.get("Hourly_sub_index"))
                    avg_sub = _parse_float(p.get("avg"))
                    if idx_id == "PM2.5" and avg_sub is not None and avg_sub >= 0.0:
                        pm25_24h_sub = round(avg_sub, 1)
                    eff_sub = hr_sub if (hr_sub is not None and hr_sub >= 0.0) else avg_sub
                    if eff_sub is not None and eff_sub >= 0.0:
                        nd = 3 if idx_id == "CO" else 1
                        concs[idx_id] = round(cpcb_subindex_to_conc(idx_id, eff_sub), nd)
                    else:
                        concs[idx_id] = None
                stations.append(
                    {
                        "state": state_name,
                        "city": city_name,
                        "station_id": st.get("siteId"),
                        "station_name": st.get("stationName"),
                        "latitude": float(lat),
                        "longitude": float(lon),
                        "timestamp_utc": _parse_cpcb_timestamp_utc(st.get("lastUpdate")),
                        "pm2_5": concs.get("PM2.5"),
                        "pm10": concs.get("PM10"),
                        "no2": concs.get("NO2"),
                        "so2": concs.get("SO2"),
                        "co": concs.get("CO"),
                        "ozone": concs.get("OZONE"),
                        "nh3": concs.get("NH3"),
                        "pm2_5_24h_subindex": pm25_24h_sub,
                    }
                )
    return stations


async def fetch_live_cpcb_all_india(
    cache: SQLiteTTLCache | None = None,
    force_refresh: bool = False,
) -> list[dict[str, Any]]:
    """Fetch live CPCB readings across all ~569 stations in India (no API key needed)."""
    ttl_cache = cache or SQLiteTTLCache()
    cache_key = CPCB_ALL_INDIA_CACHE_KEY
    if not force_refresh:
        cached = ttl_cache.get(cache_key)
        if cached is not None:
            return cached

    snap_file = ROOT_DIR / "data" / "raw" / "cpcb_openaq" / "cpcb_live_snapshot.json"
    try:
        async with httpx.AsyncClient(headers={"User-Agent": "airshed-attribution/0.1"}) as client:
            text = await _get_text_with_retry(client, CPCB_LIVE_URL)
        raw = json.loads(text)
    except (httpx.RequestError, httpx.HTTPStatusError):
        if snap_file.exists():
            raw = json.loads(snap_file.read_text(encoding="utf-8"))
        else:
            raise

    stations = parse_cpcb_rss_payload(raw)

    ttl_cache.set(cache_key, stations)
    ttl_cache.record_live_history(stations)
    return stations


async def fetch_live_cpcb_stations(
    city: str | None = None,
    cache: SQLiteTTLCache | None = None,
    force_refresh: bool = False,
) -> list[dict[str, Any]]:
    """Fetch live readings for all CPCB/SPCB stations in the configured city (cached 45 min)."""
    cfg = get_airshed_config(city)
    all_stations = await fetch_live_cpcb_all_india(cache=cache, force_refresh=force_refresh)
    return [s for s in all_stations if cfg.matches_city_station(str(s.get("city", "")))]


async def fetch_live_cpcb_hyderabad(
    cache: SQLiteTTLCache | None = None,
    force_refresh: bool = False,
) -> list[dict[str, Any]]:
    """Backwards-compatible wrapper for Hyderabad live station feeds."""
    return await fetch_live_cpcb_stations(city="Hyderabad", cache=cache, force_refresh=force_refresh)


async def fetch_openmeteo_hourly(
    lat: float | None = None,
    lon: float | None = None,
    past_days: int = 3,
    cache: SQLiteTTLCache | None = None,
    force_refresh: bool = False,
    city: str | None = None,
) -> dict[str, Any]:
    """Fetch recent hourly meteorology + PBLH in UTC and m/s from Open-Meteo."""
    cfg = get_airshed_config(city)
    target_lat = cfg.center_lat if lat is None else lat
    target_lon = cfg.center_lon if lon is None else lon
    ttl_cache = cache or SQLiteTTLCache()
    cache_key = f"openmeteo_forecast:{target_lat:.3f}:{target_lon:.3f}:{past_days}"
    if not force_refresh:
        cached = ttl_cache.get(cache_key)
        if cached is not None:
            return cached

    params = {
        "latitude": target_lat,
        "longitude": target_lon,
        "past_days": past_days,
        "forecast_days": 1,
        "hourly": (
            "temperature_2m,relative_humidity_2m,precipitation,surface_pressure,"
            "wind_speed_10m,wind_direction_10m,boundary_layer_height"
        ),
        "wind_speed_unit": "ms",
        "timezone": "UTC",
    }
    async with httpx.AsyncClient(headers={"User-Agent": "airshed-attribution/0.1"}) as client:
        text = await _get_text_with_retry(client, OPENMETEO_FORECAST_URL, params=params)
    data = json.loads(text)
    ttl_cache.set(cache_key, data)
    return data


async def fetch_openmeteo_spatial_grid(
    lat: float,
    lon: float,
    delta_deg: float = 0.20,
    cache: SQLiteTTLCache | None = None,
) -> dict[str, float]:
    """Fetch latest center + 4-corner Open-Meteo wind/PBLH for spatial averaging."""
    pts = [
        (lat, lon),
        (lat + delta_deg, lon),
        (lat - delta_deg, lon),
        (lat, lon + delta_deg),
        (lat, lon - delta_deg),
    ]
    ttl_cache = cache or SQLiteTTLCache()
    cache_key = f"openmeteo_spatial:{lat:.2f}:{lon:.2f}"
    cached = ttl_cache.get(cache_key)
    if cached is not None:
        return cached

    lats_str = ",".join(f"{p[0]:.3f}" for p in pts)
    lons_str = ",".join(f"{p[1]:.3f}" for p in pts)
    params = {
        "latitude": lats_str,
        "longitude": lons_str,
        "past_days": 1,
        "forecast_days": 1,
        "hourly": "wind_speed_10m,wind_direction_10m,boundary_layer_height,temperature_2m,relative_humidity_2m",
        "wind_speed_unit": "ms",
        "timezone": "UTC",
    }
    async with httpx.AsyncClient(headers={"User-Agent": "airshed-attribution/0.1"}) as client:
        text = await _get_text_with_retry(client, OPENMETEO_FORECAST_URL, params=params)
    raw = json.loads(text)
    items = raw if isinstance(raw, list) else [raw]

    us, vs, pblhs, temps, rhs = [], [], [], [], []
    for item in items:
        h = item.get("hourly", {})
        ws = h.get("wind_speed_10m", [1.5])[-1] or 1.5
        wd = h.get("wind_direction_10m", [180.0])[-1] or 180.0
        rad = np.deg2rad(wd)
        us.append(float(-ws * np.sin(rad)))
        vs.append(float(-ws * np.cos(rad)))
        pblhs.append(float(h.get("boundary_layer_height", [500.0])[-1] or 500.0))
        temps.append(float(h.get("temperature_2m", [26.0])[-1] or 26.0))
        rhs.append(float(h.get("relative_humidity_2m", [60.0])[-1] or 60.0))

    summary = {
        "u_wind": float(np.mean(us)),
        "v_wind": float(np.mean(vs)),
        "wind_speed_10m": float(np.hypot(np.mean(us), np.mean(vs))),
        "pblh_m": float(np.mean(pblhs)),
        "pblh_spatial_std": float(np.std(pblhs)),
        "temperature_2m": float(np.mean(temps)),
        "relative_humidity_2m": float(np.mean(rhs)),
    }
    ttl_cache.set(cache_key, summary)
    return summary


async def fetch_openmeteo_past_winds(
    lat: float,
    lon: float,
    past_days: int = 1,
    cache: SQLiteTTLCache | None = None,
) -> list[dict[str, Any]]:
    """Fetch trailing 24-48h hourly Open-Meteo winds & PBLH quantized cleanly at 0.1 deg."""
    ttl_cache = cache or SQLiteTTLCache()
    q_lat = round(float(lat), 1)
    q_lon = round(float(lon), 1)
    cache_key = f"openmeteo_past_winds:{q_lat:.1f}:{q_lon:.1f}:{past_days}"
    cached = ttl_cache.get(cache_key)
    if cached is not None:
        return cached

    params = {
        "latitude": q_lat,
        "longitude": q_lon,
        "past_days": past_days,
        "forecast_days": 1,
        "hourly": (
            "temperature_2m,relative_humidity_2m,precipitation,surface_pressure,"
            "wind_speed_10m,wind_direction_10m,boundary_layer_height"
        ),
        "wind_speed_unit": "ms",
        "timezone": "UTC",
    }
    async with httpx.AsyncClient(headers={"User-Agent": "airshed-attribution/0.1"}) as client:
        text = await _get_text_with_retry(client, OPENMETEO_FORECAST_URL, params=params)
    h = json.loads(text).get("hourly", {})
    times = h.get("time", [])
    now_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M")

    series: list[dict[str, Any]] = []
    ws_arr = h.get("wind_speed_10m", [])
    wd_arr = h.get("wind_direction_10m", [])
    pb_arr = h.get("boundary_layer_height", [])
    t_arr = h.get("temperature_2m", [])
    rh_arr = h.get("relative_humidity_2m", [])
    pr_arr = h.get("precipitation", [])
    sp_arr = h.get("surface_pressure", [])

    for idx, ts in enumerate(times):
        if str(ts) > now_iso:
            break
        ws = float(ws_arr[idx] if idx < len(ws_arr) and ws_arr[idx] is not None else 1.5)
        wd = float(wd_arr[idx] if idx < len(wd_arr) and wd_arr[idx] is not None else 180.0)
        rad = np.deg2rad(wd)
        series.append(
            {
                "timestamp_utc": f"{ts}:00+00:00",
                "u_wind": float(-ws * np.sin(rad)),
                "v_wind": float(-ws * np.cos(rad)),
                "wind_speed_10m": ws,
                "pblh_m": float(pb_arr[idx] if idx < len(pb_arr) and pb_arr[idx] is not None else 480.0),
                "temperature_2m": float(t_arr[idx] if idx < len(t_arr) and t_arr[idx] is not None else 26.0),
                "relative_humidity_2m": float(rh_arr[idx] if idx < len(rh_arr) and rh_arr[idx] is not None else 60.0),
                "precipitation": float(pr_arr[idx] if idx < len(pr_arr) and pr_arr[idx] is not None else 0.0),
                "surface_pressure": float(sp_arr[idx] if idx < len(sp_arr) and sp_arr[idx] is not None else 960.0),
            }
        )
    tail_n = 28 if past_days <= 1 else 72
    series = series[-tail_n:]
    ttl_cache.set(cache_key, series)
    return series


async def fetch_openmeteo_air_quality(
    lat: float,
    lon: float,
    past_days: int = 1,
    cache: SQLiteTTLCache | None = None,
) -> list[dict[str, Any]]:
    """Fetch free CAMS hourly PM2.5, PM10, dust, NO2, SO2, O3, and CO (mg/m^3) quantized at 0.25 deg."""
    ttl_cache = cache or SQLiteTTLCache()
    q_lat = round(float(lat) * 4.0) / 4.0
    q_lon = round(float(lon) * 4.0) / 4.0
    cache_key = f"openmeteo_aq:{q_lat:.2f}:{q_lon:.2f}:{past_days}"
    cached = ttl_cache.get(cache_key)
    if cached is not None:
        return cached

    params = {
        "latitude": round(q_lat, 3),
        "longitude": round(q_lon, 3),
        "past_days": past_days,
        "forecast_days": 1,
        "hourly": "pm2_5,pm10,dust,nitrogen_dioxide,sulphur_dioxide,ozone,carbon_monoxide",
        "timezone": "UTC",
    }
    async with httpx.AsyncClient(headers={"User-Agent": "airshed-attribution/0.1"}) as client:
        text = await _get_text_with_retry(client, OPENMETEO_AQ_URL, params=params)
    h = json.loads(text).get("hourly", {})
    times = h.get("time", [])
    now_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M")

    pm_arr = h.get("pm2_5", [])
    pm10_arr = h.get("pm10", [])
    du_arr = h.get("dust", [])
    no_arr = h.get("nitrogen_dioxide", [])
    so_arr = h.get("sulphur_dioxide", [])
    o3_arr = h.get("ozone", [])
    co_arr = h.get("carbon_monoxide", [])

    rows: list[dict[str, Any]] = []
    for idx, ts in enumerate(times):
        if str(ts) > now_iso:
            break
        co_ug = float(co_arr[idx] if idx < len(co_arr) and co_arr[idx] is not None else 550.0)
        rows.append(
            {
                "timestamp_utc": f"{ts}:00+00:00",
                "pm2_5": float(pm_arr[idx] if idx < len(pm_arr) and pm_arr[idx] is not None else 25.0),
                "pm10": float(pm10_arr[idx] if idx < len(pm10_arr) and pm10_arr[idx] is not None else 52.0),
                "dust": float(du_arr[idx] if idx < len(du_arr) and du_arr[idx] is not None else 5.0),
                "no2": float(no_arr[idx] if idx < len(no_arr) and no_arr[idx] is not None else 12.0),
                "so2": float(so_arr[idx] if idx < len(so_arr) and so_arr[idx] is not None else 6.0),
                "o3": float(o3_arr[idx] if idx < len(o3_arr) and o3_arr[idx] is not None else 35.0),
                # Open-Meteo returns CO in ug/m^3; divide by 1000 for CPCB mg/m^3 consistency
                "co": round(co_ug / 1000.0, 3),
            }
        )
    tail_n = 28 if past_days <= 1 else 72
    rows = rows[-tail_n:]
    ttl_cache.set(cache_key, rows)
    return rows


INDIA_ENV_GRID_CACHE_KEY = "india_env_grid:8x8:v2"


async def fetch_india_wind_and_cams_grid(
    cache: SQLiteTTLCache | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Fetch 8x8 gridded live wind, PBLH, rain, and multi-pollutant CAMS over India in 2 requests."""
    ttl_cache = cache or SQLiteTTLCache()
    cache_key = INDIA_ENV_GRID_CACHE_KEY
    if not force_refresh:
        cached = ttl_cache.get(cache_key)
        if cached is not None:
            return cached

    lats = np.round(np.linspace(7.5, 35.5, 8), 2).tolist()
    lons = np.round(np.linspace(68.5, 96.0, 8), 2).tolist()
    pt_lats = [la for la in lats for _ in lons]
    pt_lons = [lo for _ in lats for lo in lons]
    lats_str = ",".join(str(v) for v in pt_lats)
    lons_str = ",".join(str(v) for v in pt_lons)

    now_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:00")

    async with httpx.AsyncClient(headers={"User-Agent": "airshed-attribution/0.1"}) as client:
        w_text, aq_text = await asyncio_gather_text(client, lats_str, lons_str)

    w_items = json.loads(w_text)
    aq_items = json.loads(aq_text)
    if isinstance(w_items, dict):
        w_items = [w_items]
    if isinstance(aq_items, dict):
        aq_items = [aq_items]

    u_vals: list[float] = []
    v_vals: list[float] = []
    cams_pts: list[dict[str, float]] = []

    ref_times = w_items[0].get("hourly", {}).get("time", []) if w_items else []
    cur_idx = next((i for i, t in enumerate(ref_times) if str(t) >= now_iso), max(len(ref_times) - 1, 0))
    hist_start = max(0, cur_idx - 24)
    hist_indices = list(range(hist_start, cur_idx + 1))

    hourly_frames: list[dict[str, Any]] = []
    for k_idx in hist_indices:
        fu: list[float] = []
        fv: list[float] = []
        fpbl: list[float] = []
        frain: list[float] = []
        fpm: list[float] = []
        fpm10: list[float] = []
        fdu: list[float] = []
        fno2: list[float] = []
        fso2: list[float] = []
        fo3: list[float] = []
        fco: list[float] = []
        for idx in range(len(pt_lats)):
            wh = w_items[idx].get("hourly", {}) if idx < len(w_items) else {}
            ws_list = wh.get("wind_speed_10m", [1.5])
            wd_list = wh.get("wind_direction_10m", [180.0])
            pb_list = wh.get("boundary_layer_height", [500.0])
            rn_list = wh.get("precipitation", [0.0])
            ws = float(ws_list[k_idx] if k_idx < len(ws_list) and ws_list[k_idx] is not None else 1.5)
            wd = float(wd_list[k_idx] if k_idx < len(wd_list) and wd_list[k_idx] is not None else 180.0)
            pb = float(pb_list[k_idx] if k_idx < len(pb_list) and pb_list[k_idx] is not None else 500.0)
            rn = float(rn_list[k_idx] if k_idx < len(rn_list) and rn_list[k_idx] is not None else 0.0)
            rad = np.deg2rad(wd)
            fu.append(round(float(-ws * np.sin(rad)), 2))
            fv.append(round(float(-ws * np.cos(rad)), 2))
            fpbl.append(round(pb, 0))
            frain.append(round(rn, 2))

            aqh = aq_items[idx].get("hourly", {}) if idx < len(aq_items) else {}
            pm_l = aqh.get("pm2_5", [20.0])
            p10_l = aqh.get("pm10", [42.0])
            du_l = aqh.get("dust", [4.0])
            n2_l = aqh.get("nitrogen_dioxide", [12.0])
            s2_l = aqh.get("sulphur_dioxide", [6.0])
            o3_l = aqh.get("ozone", [35.0])
            co_l = aqh.get("carbon_monoxide", [520.0])
            aq_k = min(k_idx, max(len(pm_l) - 1, 0))
            fpm.append(round(float(pm_l[aq_k] if aq_k < len(pm_l) and pm_l[aq_k] is not None else 20.0), 1))
            fpm10.append(round(float(p10_l[aq_k] if aq_k < len(p10_l) and p10_l[aq_k] is not None else 42.0), 1))
            fdu.append(round(float(du_l[aq_k] if aq_k < len(du_l) and du_l[aq_k] is not None else 4.0), 1))
            fno2.append(round(float(n2_l[aq_k] if aq_k < len(n2_l) and n2_l[aq_k] is not None else 12.0), 1))
            fso2.append(round(float(s2_l[aq_k] if aq_k < len(s2_l) and s2_l[aq_k] is not None else 6.0), 1))
            fo3.append(round(float(o3_l[aq_k] if aq_k < len(o3_l) and o3_l[aq_k] is not None else 35.0), 1))
            co_ug = float(co_l[aq_k] if aq_k < len(co_l) and co_l[aq_k] is not None else 520.0)
            fco.append(round(co_ug / 1000.0, 3))

        ts_lbl = str(ref_times[k_idx]) + ":00+00:00" if k_idx < len(ref_times) else now_iso
        hourly_frames.append(
            {
                "timestamp_utc": ts_lbl,
                "u": fu,
                "v": fv,
                "pblh_m": fpbl,
                "precipitation": frain,
                "pm2_5": fpm,
                "pm10": fpm10,
                "dust": fdu,
                "no2": fno2,
                "so2": fso2,
                "o3": fo3,
                "co": fco,
            }
        )

    if hourly_frames:
        last_f = hourly_frames[-1]
        u_vals = last_f["u"]
        v_vals = last_f["v"]
        cams_pts = [
            {
                "lat": la,
                "lon": lo,
                "pm2_5": pm_v,
                "pm10": p10_v,
                "dust": du_v,
                "no2": n2_v,
                "so2": s2_v,
                "o3": o3_v,
                "co": co_v,
            }
            for la, lo, pm_v, p10_v, du_v, n2_v, s2_v, o3_v, co_v in zip(
                pt_lats,
                pt_lons,
                last_f["pm2_5"],
                last_f["pm10"],
                last_f["dust"],
                last_f["no2"],
                last_f["so2"],
                last_f["o3"],
                last_f["co"],
            )
        ]

    payload = {
        "wind_grid": {
            "lats": lats,
            "lons": lons,
            "u": u_vals,
            "v": v_vals,
        },
        "cams_points": cams_pts,
        "history": hourly_frames,
    }
    ttl_cache.set(cache_key, payload)
    return payload


async def asyncio_gather_text(
    client: httpx.AsyncClient, lats_str: str, lons_str: str
) -> tuple[str, str]:
    import asyncio

    w_coro = _get_text_with_retry(
        client,
        OPENMETEO_FORECAST_URL,
        params={
            "latitude": lats_str,
            "longitude": lons_str,
            "past_days": 1,
            "forecast_days": 1,
            "hourly": "wind_speed_10m,wind_direction_10m,boundary_layer_height,precipitation",
            "wind_speed_unit": "ms",
            "timezone": "UTC",
        },
    )
    aq_coro = _get_text_with_retry(
        client,
        OPENMETEO_AQ_URL,
        params={
            "latitude": lats_str,
            "longitude": lons_str,
            "past_days": 1,
            "forecast_days": 1,
            "hourly": "pm2_5,pm10,dust,nitrogen_dioxide,sulphur_dioxide,ozone,carbon_monoxide",
            "timezone": "UTC",
        },
    )
    return await asyncio.gather(w_coro, aq_coro)


async def fetch_firms_recent(
    city: str | None = None,
    cache: SQLiteTTLCache | None = None,
    force_refresh: bool = False,
    clip_to_city_ring: bool = True,
) -> list[dict[str, Any]]:
    """Fetch active fires across India or inside configured upwind ring (no key required)."""
    cfg = get_airshed_config(city)
    ttl_cache = cache or SQLiteTTLCache()
    scope = cfg.ue_slug if clip_to_city_ring else "all_india"
    cache_key = f"firms_recent:{scope}"
    if not force_refresh:
        cached = ttl_cache.get(cache_key)
        if cached is not None:
            return cached

    map_key = os.getenv("NASA_FIRMS_MAP_KEY", "").strip()
    if map_key and clip_to_city_ring:
        bbox_str = (
            f"{cfg.upwind_bbox.min_lon},{cfg.upwind_bbox.min_lat},"
            f"{cfg.upwind_bbox.max_lon},{cfg.upwind_bbox.max_lat}"
        )
        url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{map_key}/VIIRS_NOAA20_NRT/{bbox_str}/2"
    else:
        url = FIRMS_PUBLIC_VIIRS_7D_URL

    async with httpx.AsyncClient(headers={"User-Agent": "airshed-attribution/0.1"}) as client:
        csv_text = await _get_text_with_retry(client, url)

    df = pd.read_csv(io.StringIO(csv_text))
    if not df.empty and {"latitude", "longitude"}.issubset(df.columns):
        if clip_to_city_ring:
            df = df[bbox_mask(cfg.upwind_bbox, df)].copy()
        else:
            # Restrict South Asia feed strictly inside India's polygon boundary
            df = filter_df_inside_india(df)
    records = df.to_dict(orient="records")
    ttl_cache.set(cache_key, records)
    return records


async def fetch_openaq_v3_locations(
    city: str | None = None,
    cache: SQLiteTTLCache | None = None,
    force_refresh: bool = False,
) -> list[dict[str, Any]]:
    """Query OpenAQ v3 stations around the configured city when OPENAQ_API_KEY is set."""
    api_key = os.getenv("OPENAQ_API_KEY", "").strip()
    if not api_key:
        return []

    cfg = get_airshed_config(city)
    ttl_cache = cache or SQLiteTTLCache()
    cache_key = f"openaq_v3:{cfg.ue_slug}_locations"
    if not force_refresh:
        cached = ttl_cache.get(cache_key)
        if cached is not None:
            return cached

    url = "https://api.openaq.org/v3/locations"
    params = {"coordinates": f"{cfg.center_lat},{cfg.center_lon}", "radius": 25000, "limit": 50}
    headers = {"X-API-Key": api_key, "User-Agent": "airshed-attribution/0.1"}
    async with httpx.AsyncClient() as client:
        text = await _get_text_with_retry(client, url, params=params, headers=headers)
    results = json.loads(text).get("results", [])
    ttl_cache.set(cache_key, results)
    return results
