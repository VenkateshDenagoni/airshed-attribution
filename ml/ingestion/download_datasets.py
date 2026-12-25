"""Reproducible dataset downloader and multi-city slice builder."""

from __future__ import annotations

import hashlib
import http.client
import json
import logging
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import duckdb
import pandas as pd

from ml.config import ROOT_DIR, AirshedConfig, get_airshed_config
from ml.ingestion.spatial_index import bbox_contains

logger = logging.getLogger(__name__)

RAW_DIR = ROOT_DIR / "data" / "raw"

CPCB_HOURLY_PARQUET_URL = (
    "https://github.com/Vonter/india-cpcb-aqi/releases/download/dataset/"
    "cpcb-hourly-air-quality.parquet"
)


def get_pinned_downloads(cfg: AirshedConfig) -> list[tuple[str, Path]]:
    downloads: list[tuple[str, Path]] = []
    if cfg.has_ue_archive:
        downloads.extend(
            [
                (cfg.ue_2018_url, RAW_DIR / "urbanemissions" / Path(cfg.ue_2018_url).name),
                (cfg.ue_2030_url, RAW_DIR / "urbanemissions" / Path(cfg.ue_2030_url).name),
            ]
        )
    downloads.extend(
        [
            (
                "https://zenodo.org/api/records/6919069/files/APnA_50airsheds_PM25_Source_Apportionment_CAMxOutputs.csv/content",
                RAW_DIR / "urbanemissions" / "APnA_50airsheds_PM25_Source_Apportionment_CAMxOutputs.csv",
            ),
            (
                "https://data.humdata.org/dataset/9189d34b-b23b-4722-859a-eb40d07b0aa4/resource/fbe31b42-6e78-4285-a46e-3ee47c768274/download/ind_pm2_5_source.csv",
                RAW_DIR / "climate_trace" / "ind_pm2_5_source.csv",
            ),
            (
                "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-20-viirs-c2/csv/J1_VIIRS_C2_South_Asia_7d.csv",
                RAW_DIR / "firms_sat" / "J1_VIIRS_C2_South_Asia_7d.csv",
            ),
            (
                "https://firms.modaps.eosdis.nasa.gov/data/active_fire/modis-c6.1/csv/MODIS_C6_1_South_Asia_7d.csv",
                RAW_DIR / "firms_sat" / "MODIS_C6_1_South_Asia_7d.csv",
            ),
            (
                "https://airquality.cpcb.gov.in/caaqms/iit_rss_feed_with_coordinates",
                RAW_DIR / "cpcb_openaq" / "cpcb_live_snapshot.json",
            ),
        ]
    )
    return downloads


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_with_retry(url: str, dest: Path, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest

    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 airshed-attribution/0.1"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    out.write(chunk)
            tmp.replace(dest)
            return dest
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
            tmp.unlink(missing_ok=True)
            logger.warning("Download attempt %d failed for %s: %s", attempt + 1, url, exc)
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed to download {url}")


def extract_archives(cfg: AirshedConfig | None = None) -> None:
    city_cfg = cfg or get_airshed_config()
    if not city_cfg.has_ue_archive:
        return
    targets = [
        (RAW_DIR / "urbanemissions" / Path(city_cfg.ue_2018_url).name, city_cfg.raw_ue_dir(2018)),
        (RAW_DIR / "urbanemissions" / Path(city_cfg.ue_2030_url).name, city_cfg.raw_ue_dir(2030)),
    ]
    for archive_path, dest_dir in targets:
        if not archive_path.exists():
            continue
        dest_dir.mkdir(parents=True, exist_ok=True)
        if any(dest_dir.iterdir()):
            continue
        subprocess.run(["tar", "-xf", str(archive_path), "-C", str(dest_dir)], check=True)


def _find_outer_ring_site_ids(cfg: AirshedConfig) -> list[str]:
    snap_path = RAW_DIR / "cpcb_openaq" / "cpcb_live_snapshot.json"
    if not snap_path.exists():
        return []
    raw = json.loads(snap_path.read_text(encoding="utf-8"))
    outer_ids: list[str] = []
    for st in raw.get("country", []):
        for city_obj in st.get("citiesInState", []):
            cid = str(city_obj.get("cityId", "")).lower()
            if cfg.matches_city_station(cid):
                continue
            for s in city_obj.get("stationsInCity", []):
                lat, lon = s.get("latitude"), s.get("longitude")
                if (
                    lat is not None
                    and lon is not None
                    and s.get("siteId")
                    and bbox_contains(cfg.upwind_bbox, float(lon), float(lat))
                ):
                    outer_ids.append(str(s["siteId"]))
    return outer_ids


def extract_city_cpcb_hourly(city: str | None = None, start_date: str = "2022-01-01") -> Path:
    """Stream-filter city + upwind-ring CPCB stations from the national hourly Parquet via DuckDB."""
    cfg = get_airshed_config(city)
    out_path = RAW_DIR / "cpcb_openaq" / f"{cfg.ue_slug}_cpcb_hourly.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    outer_ids = _find_outer_ring_site_ids(cfg)
    outer_clause = ""
    if outer_ids:
        quoted = ", ".join(f"'{sid}'" for sid in outer_ids)
        outer_clause = f' OR "Station ID" IN ({quoted})'

    terms = [cfg.cpcb_city_query, *cfg.cpcb_city_aliases]
    city_likes = " OR ".join(f"lower(\"City\") LIKE '%{t}%'" for t in terms)

    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    query = f"""
        COPY (
            SELECT *
            FROM read_parquet('{CPCB_HOURLY_PARQUET_URL}')
            WHERE ({city_likes}{outer_clause})
              AND "Timestamp" >= TIMESTAMP '{start_date} 00:00:00'
            ORDER BY "Station ID", "Timestamp"
        ) TO '{out_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """
    con.execute(query)
    return out_path


def download_openmeteo_archive(city: str | None = None) -> Path:
    """Download 2022-2026 hourly meteorology + PBLH for the configured airshed."""
    cfg = get_airshed_config(city)
    meteo_dir = RAW_DIR / "meteo"
    meteo_dir.mkdir(parents=True, exist_ok=True)
    ranges = [
        ("2022", "2022-08-01", "2022-12-31"),
        ("2023", "2023-01-01", "2023-12-31"),
        ("2024", "2024-01-01", "2024-12-31"),
        ("2025", "2025-01-01", "2025-12-31"),
        ("2026", "2026-01-01", "2026-12-23"),
    ]
    frames: list[pd.DataFrame] = []
    for yr, s, e in ranges:
        json_path = meteo_dir / f"openmeteo_{cfg.ue_slug}_{yr}.json"
        url = (
            f"https://archive-api.open-meteo.com/v1/archive?latitude={cfg.center_lat}&longitude={cfg.center_lon}"
            f"&start_date={s}&end_date={e}"
            "&hourly=temperature_2m,relative_humidity_2m,precipitation,surface_pressure,"
            "wind_speed_10m,wind_direction_10m,boundary_layer_height"
            "&wind_speed_unit=ms&timezone=UTC"
        )
        download_with_retry(url, json_path)
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        df = pd.DataFrame(payload["hourly"])
        df["timestamp_utc"] = pd.to_datetime(df["time"], utc=True)
        frames.append(df.drop(columns=["time"]))

    full = pd.concat(frames, ignore_index=True).sort_values("timestamp_utc").drop_duplicates("timestamp_utc")
    full["pblh_is_missing"] = full["boundary_layer_height"].isna()
    out_path = meteo_dir / f"{cfg.ue_slug}_openmeteo_hourly.parquet"
    full.to_parquet(out_path, index=False)
    return out_path


def run_all(city: str | None = None, include_cpcb_history: bool = True) -> None:
    cfg = get_airshed_config(city)
    for url, dest in get_pinned_downloads(cfg):
        try:
            download_with_retry(url, dest)
            logger.info("Verified %s (%s)", dest.name, sha256_file(dest)[:12])
        except RuntimeError as exc:
            # 2030 archive is optional for cities where only 2018 exists
            if "2030emi" in url:
                logger.warning("Optional 2030 archive unavailable for %s: %s", cfg.city_name, exc)
            else:
                raise
    extract_archives(cfg)
    meteo_pq = download_openmeteo_archive(city=cfg.city_name)
    logger.info("Saved Open-Meteo archive -> %s", meteo_pq)
    if include_cpcb_history:
        cpcb_pq = extract_city_cpcb_hourly(city=cfg.city_name)
        logger.info("Saved %s CPCB hourly -> %s", cfg.city_name, cpcb_pq)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--city", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run_all(city=args.city)
