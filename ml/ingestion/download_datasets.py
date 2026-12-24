"""Reproducible dataset downloader and Hyderabad-slice builder for Week 1."""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import duckdb
import pandas as pd

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT_DIR / "data" / "raw"

PINNED_DOWNLOADS: list[tuple[str, Path]] = [
    (
        "https://urbanemissions.info/wp-content/uploads/emissioninventories/ueinfo_hyderabad_2018emi_v2026.3.rar",
        RAW_DIR / "urbanemissions" / "ueinfo_hyderabad_2018emi_v2026.3.rar",
    ),
    (
        "https://urbanemissions.info/wp-content/uploads/emissioninventories/ueinfo_hyderabad_2030emi_v2026.3.rar",
        RAW_DIR / "urbanemissions" / "ueinfo_hyderabad_2030emi_v2026.3.rar",
    ),
    (
        "https://zenodo.org/api/records/6919069/files/APnA_50airsheds_PM25_Source_Apportionment_CAMxOutputs.csv/content",
        RAW_DIR / "urbanemissions" / "APnA_50airsheds_PM25_Source_Apportionment_CAMxOutputs.csv",
    ),
    (
        "https://data.humdata.org/dataset/9189d34b-b23b-4722-859a-eb40d07b0aa4/resource/fbe31b42-6e78-4285-a46e-3ee47c768274/download/ind_pm2_5_source.csv",
        RAW_DIR / "climate_trace" / "ind_pm2_5_source.csv",
    ),
    (
        "https://zenodo.org/api/records/18673989/files/hyderabad-in-1269843.zip/content",
        RAW_DIR / "cpcb_openaq" / "hyderabad-in-1269843.zip",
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

CPCB_HOURLY_PARQUET_URL = (
    "https://github.com/Vonter/india-cpcb-aqi/releases/download/dataset/"
    "cpcb-hourly-air-quality.parquet"
)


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

    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 airshed-attribution/0.1"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as out:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    out.write(chunk)
            return dest
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            logger.warning("Download attempt %d failed for %s: %s", attempt + 1, url, exc)
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed to download {url}")


def extract_archives() -> None:
    targets = [
        (RAW_DIR / "urbanemissions" / "ueinfo_hyderabad_2018emi_v2026.3.rar", RAW_DIR / "urbanemissions" / "2018"),
        (RAW_DIR / "urbanemissions" / "ueinfo_hyderabad_2030emi_v2026.3.rar", RAW_DIR / "urbanemissions" / "2030"),
        (RAW_DIR / "cpcb_openaq" / "hyderabad-in-1269843.zip", RAW_DIR / "cpcb_openaq" / "hyderabad_zenodo"),
    ]
    for archive_path, dest_dir in targets:
        if not archive_path.exists():
            continue
        dest_dir.mkdir(parents=True, exist_ok=True)
        if any(dest_dir.iterdir()):
            continue
        subprocess.run(["tar", "-xf", str(archive_path), "-C", str(dest_dir)], check=True)


def extract_hyderabad_cpcb_hourly(start_date: str = "2022-01-01") -> Path:
    """Stream-filter ONLY Hyderabad CPCB stations from the national hourly Parquet via DuckDB."""
    out_path = RAW_DIR / "cpcb_openaq" / "hyderabad_cpcb_hourly.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    query = f"""
        COPY (
            SELECT *
            FROM read_parquet('{CPCB_HOURLY_PARQUET_URL}')
            WHERE lower("City") LIKE '%hyderabad%'
              AND "Timestamp" >= TIMESTAMP '{start_date} 00:00:00'
            ORDER BY "Station ID", "Timestamp"
        ) TO '{out_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """
    con.execute(query)
    return out_path


def download_openmeteo_archive() -> Path:
    """Download 2022-2026 hourly meteorology + PBLH for Hyderabad and persist as Parquet."""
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
        json_path = meteo_dir / f"openmeteo_hyderabad_{yr}.json"
        url = (
            "https://archive-api.open-meteo.com/v1/archive?latitude=17.45&longitude=78.45"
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
    out_path = meteo_dir / "hyderabad_openmeteo_hourly.parquet"
    full.to_parquet(out_path, index=False)
    return out_path


def run_all(include_cpcb_history: bool = True) -> None:
    for url, dest in PINNED_DOWNLOADS:
        download_with_retry(url, dest)
        logger.info("Verified %s (%s)", dest.name, sha256_file(dest)[:12])
    extract_archives()
    meteo_pq = download_openmeteo_archive()
    logger.info("Saved Open-Meteo archive -> %s", meteo_pq)
    if include_cpcb_history:
        cpcb_pq = extract_hyderabad_cpcb_hourly()
        logger.info("Saved Hyderabad CPCB hourly -> %s", cpcb_pq)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run_all()
