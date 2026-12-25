"""Unit tests for Week 1 ingestion, spatial indexing, and mass balance."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ml.config import get_airshed_config
from ml.ingestion.fetch_live import (
    SQLiteTTLCache,
    _parse_cpcb_timestamp_utc,
    conc_to_cpcb_subindex,
    cpcb_subindex_to_conc,
    filter_df_inside_india,
    parse_cpcb_rss_payload,
)
from ml.ingestion.load_priors import SECTORS, load_urbanemissions_grid
from ml.ingestion.spatial_index import CITY_BBOX, AirshedSpatialIndex, latlon_to_local_km


def test_latlon_to_local_km_origin_zero() -> None:
    dx, dy = latlon_to_local_km(17.45, 78.45, ref_lat=17.45, ref_lon=78.45)
    assert np.isclose(dx, 0.0)
    assert np.isclose(dy, 0.0)


def test_sqlite_ttl_cache_roundtrip(tmp_path: Path) -> None:
    cache = SQLiteTTLCache(db_path=tmp_path / "cache.sqlite", default_ttl_minutes=30)
    assert cache.get("missing") is None
    cache.set("k1", {"station": "Sanathnagar", "pm2_5": 88.5})
    assert cache.get("k1") == {"station": "Sanathnagar", "pm2_5": 88.5}
    assert cache.get("k1", ttl_seconds=-1) is None

    inserted = cache.record_live_history(
        [
            {
                "station_id": "site_1",
                "city": "Delhi",
                "timestamp_utc": "2026-12-24T12:00:00+00:00",
                "pm2_5": 185.0,
                "pm10": 260.0,
                "no2": 48.0,
                "so2": 14.0,
            }
        ]
    )
    assert inserted == 1
    hist = cache.get_recent_station_history(["site_1"], hours=24)
    assert len(hist) == 1
    assert float(hist.iloc[0]["pm2_5"]) == 185.0


def test_cpcb_timestamp_ist_to_utc() -> None:
    utc_iso = _parse_cpcb_timestamp_utc("24-12-2026 15:00:00")
    assert utc_iso == "2026-12-24T09:30:00+00:00"


def test_cpcb_rss_subindex_inversion_and_parser() -> None:
    # Verified CPCB IND-AQI physical inversion on NSUT Jaffarpur sample
    pm25_conc = cpcb_subindex_to_conc("PM2.5", 378.0)
    pm10_conc = cpcb_subindex_to_conc("PM10", 251.0)
    co_conc = cpcb_subindex_to_conc("CO", 81.0)
    assert 215.0 < pm25_conc < 225.0
    assert 295.0 < pm10_conc < 305.0
    assert pm25_conc < pm10_conc
    assert 1.55 < co_conc < 1.70
    assert conc_to_cpcb_subindex("PM2.5", pm25_conc) == 378

    sample_rss = {
        "country": [
            {
                "stateId": "Delhi",
                "citiesInState": [
                    {
                        "cityId": "Delhi",
                        "stationsInCity": [
                            {
                                "siteId": "site_test",
                                "stationName": "Test Station",
                                "latitude": 28.6,
                                "longitude": 77.2,
                                "lastUpdate": "24-12-2026 15:00:00",
                                "pollutants": [
                                    {"indexId": "PM2.5", "avg": "346", "Hourly_sub_index": "NA"},
                                    {"indexId": "CO", "avg": "97", "Hourly_sub_index": "81"},
                                ],
                            }
                        ],
                    }
                ],
            }
        ]
    }
    parsed = parse_cpcb_rss_payload(sample_rss)
    assert len(parsed) == 1
    assert np.isclose(parsed[0]["pm2_5"], 179.1, atol=0.3)
    assert parsed[0]["pm2_5_24h_subindex"] == 346.0
    assert np.isclose(parsed[0]["co"], 1.612, atol=0.05)


def test_urbanemissions_grid_schema_and_mass_conservation() -> None:
    cfg = get_airshed_config("Hyderabad")
    grid_path = cfg.raw_ue_dir(2018)
    if not grid_path.exists():
        return
    df = load_urbanemissions_grid(year=2018, ue_dir=grid_path, city="Hyderabad")
    assert len(df) == 3600 * len(SECTORS)
    assert int(df.isna().sum().sum()) == 0
    assert df["midlong"].between(CITY_BBOX.min_lon, CITY_BBOX.max_lon).all()
    assert df["midlat"].between(CITY_BBOX.min_lat, CITY_BBOX.max_lat).all()
    reconstructed = df["FPRM"] + df["PEC"] + df["POA"]
    assert np.allclose(df["pm2_5_tpy"], reconstructed, atol=1e-10)

    idx = AirshedSpatialIndex(df)
    snapped = idx.nearest_cell(17.45595, 78.43322)
    assert snapped["distance_km"] < 1.0
    assert isinstance(snapped["grid_id"], str)

    import pandas as pd

    test_pts = pd.DataFrame(
        [
            {"name": "Delhi", "latitude": 28.61, "longitude": 77.21},
            {"name": "Mumbai", "latitude": 19.07, "longitude": 72.88},
            {"name": "Myanmar", "latitude": 20.50, "longitude": 96.20},
            {"name": "Pakistan", "latitude": 31.50, "longitude": 74.30},
        ]
    )
    filtered = filter_df_inside_india(test_pts)
    assert set(filtered["name"]) == {"Delhi", "Mumbai"}

    if cfg.raw_ue_dir(2030).exists():
        df_2026 = load_urbanemissions_grid(year=2026, city="Hyderabad")
        assert len(df_2026) == 3600 * len(SECTORS)
        assert (df_2026["year"] == 2026).all()
        assert df_2026["pm2_5_tpy"].sum() >= df["pm2_5_tpy"].sum()
