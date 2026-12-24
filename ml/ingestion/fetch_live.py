"""Async live data ingestion with SQLite TTL caching for all-India CPCB, Open-Meteo, and FIRMS."""

from __future__ import annotations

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
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from ml.config import ROOT_DIR, get_airshed_config
from ml.ingestion.spatial_index import bbox_mask

DEFAULT_CACHE_PATH = ROOT_DIR / "data" / "cache.sqlite"

CPCB_LIVE_URL = "https://airquality.cpcb.gov.in/caaqms/iit_rss_feed_with_coordinates"
OPENMETEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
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

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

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


async def fetch_live_cpcb_all_india(
    cache: SQLiteTTLCache | None = None,
    force_refresh: bool = False,
) -> list[dict[str, Any]]:
    """Fetch live CPCB readings across all ~569 stations in India (no API key needed)."""
    ttl_cache = cache or SQLiteTTLCache()
    cache_key = "cpcb_live:all_india"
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
                pols = {p["indexId"]: _parse_float(p.get("avg")) for p in st.get("pollutants", [])}
                stations.append(
                    {
                        "state": state_name,
                        "city": city_name,
                        "station_id": st.get("siteId"),
                        "station_name": st.get("stationName"),
                        "latitude": float(lat),
                        "longitude": float(lon),
                        "timestamp_utc": _parse_cpcb_timestamp_utc(st.get("lastUpdate")),
                        "pm2_5": pols.get("PM2.5"),
                        "pm10": pols.get("PM10"),
                        "no2": pols.get("NO2"),
                        "so2": pols.get("SO2"),
                        "co": pols.get("CO"),
                        "ozone": pols.get("OZONE"),
                        "nh3": pols.get("NH3"),
                    }
                )

    ttl_cache.set(cache_key, stations)
    return stations


async def fetch_live_cpcb_stations(
    city: str | None = None,
    cache: SQLiteTTLCache | None = None,
    force_refresh: bool = False,
) -> list[dict[str, Any]]:
    """Fetch live readings for all CPCB/SPCB stations in the configured city (cached 45 min)."""
    cfg = get_airshed_config(city)
    all_stations = await fetch_live_cpcb_all_india(cache=cache, force_refresh=force_refresh)
    return [s for s in all_stations if cfg.cpcb_city_query in str(s.get("city", "")).lower()]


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
            # Restrict South Asia feed cleanly to India bounding box
            df = df[df["longitude"].between(68.0, 97.5) & df["latitude"].between(6.5, 37.5)].copy()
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
