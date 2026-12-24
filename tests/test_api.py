"""API integration tests for /api/health, /api/attribute, /api/simulate, /api/india, and <500 ms latency."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import app
from ml.ingestion.fetch_live import SQLiteTTLCache


def test_health_attribute_and_simulate_end_to_end() -> None:
    with TestClient(app) as client:
        # 1. /api/health
        h_resp = client.get("/api/health")
        assert h_resp.status_code == 200
        h = h_resp.json()
        assert h["status"] == "ok"
        assert h["city"] == "Hyderabad"
        assert h["grid_cells"] == 3600
        assert h["station_count"] >= 14
        assert "Hyderabad" in h["trained_cities"]
        assert "Bengaluru" in h["configured_cities"]
        assert len(h["available_timestamps"]) > 0
        assert h["artifacts_loaded"]["airshed_grid"] is True
        assert h["artifacts_loaded"]["stage4_surrogate"] is True
        assert h["artifacts_loaded"]["stage5_shap"] is True

        # 2. /api/attribute latency & mass-conservation check (warmed-up single click)
        t0 = time.perf_counter()
        a_resp = client.get("/api/attribute", params={"lat": 17.45, "lon": 78.45, "mode": "historical"})
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert a_resp.status_code == 200
        attr = a_resp.json()
        assert attr["data_mode"] == "historical_cached"
        assert attr["mass_residual_pct"] < 5.0
        assert elapsed_ms < 500.0, f"/api/attribute took {elapsed_ms:.1f} ms (> 500 ms)"
        assert attr["upwind_plume_geojson"]["type"] == "Feature"
        assert len(attr["sankey_nodes"]) >= 5
        assert len(attr["sankey_links"]) >= 4
        assert len(attr["shap_drivers"]) == 8

        # Check Sankey conservation: source shares sum roughly to total_pm25_ug
        src_sum = sum(attr["sector_shares_ug"].values())
        assert abs(src_sum - attr["total_pm25_ug"]) < 0.2

        # 3. /api/simulate mitigation scenario + propagated Stage 3 covariance error bands
        s_base = client.post(
            "/api/simulate",
            json={"lat": 17.45, "lon": 78.45, "city": "Hyderabad", "multipliers": {}},
        ).json()
        s_resp = client.post(
            "/api/simulate",
            json={
                "lat": 17.45,
                "lon": 78.45,
                "city": "Hyderabad",
                "multipliers": {"transport": 0.2, "dust": 0.5, "waste": 0.2},
            },
        )
        assert s_resp.status_code == 200
        sim = s_resp.json()
        assert sim["simulated_pm25"] < sim["baseline_pm25"]
        assert sim["delta_pm25"] < 0.0
        assert sim["inference_ms"] < 500.0

        # Transport uncertainty CI width shrinks when transport emissions drop by 80%
        base_tr = next(
            (n for n in s_base["sankey_nodes"] if n["name"] == "Transport"), None
        )
        mit_tr = next(
            (n for n in sim["sankey_nodes"] if n["name"] == "Transport"), None
        )
        if base_tr and mit_tr and base_tr["ci_high_ug"] is not None and mit_tr["ci_high_ug"] is not None:
            assert (mit_tr["ci_high_ug"] - mit_tr["ci_low_ug"]) <= (
                base_tr["ci_high_ug"] - base_tr["ci_low_ug"]
            )


def test_india_overview_endpoint_zero_api_key() -> None:
    with TestClient(app) as client:
        r = client.get("/api/india")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["api_key_required"] is False
        assert body["total_stations"] >= 400
        assert body["total_cities"] >= 100
        assert len(body["cities"]) == 9
        assert len(body["point_sources"]) > 0
        assert len(body["firms_fires"]) > 0


def test_live_cache_path_and_multicity_switching(tmp_path: Path) -> None:
    with TestClient(app) as client:
        engine = app.state.engine
        orig_cache = engine._ttl_cache
        engine._ttl_cache = SQLiteTTLCache(db_path=tmp_path / "test_live_cache.sqlite")
        try:
            # Seed isolated TTL cache entries to verify live Stage 3 MAP + <500ms latency
            engine._ttl_cache.set(
                "openmeteo_spatial:17.45:78.45",
                {
                    "u_wind": 2.1,
                    "v_wind": -1.4,
                    "wind_speed_10m": 2.52,
                    "pblh_m": 620.0,
                    "pblh_spatial_std": 35.0,
                    "temperature_2m": 27.5,
                    "relative_humidity_2m": 58.0,
                },
            )
            # Ensure All-India CPCB station cache is populated cleanly
            assert client.get("/api/india").status_code == 200

            t0 = time.perf_counter()
            live_resp = client.get(
                "/api/attribute",
                params={"lat": 17.45, "lon": 78.45, "city": "Hyderabad", "mode": "live"},
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert live_resp.status_code == 200
            live_body = live_resp.json()
            assert live_body["data_mode"] == "live"
            assert live_body["mass_residual_pct"] < 5.0
            assert elapsed_ms < 500.0
        finally:
            engine._ttl_cache = orig_cache

        # If Bengaluru pipeline has been built, verify seamless multi-city switching
        h = client.get("/api/health").json()
        if "Bengaluru" in h["trained_cities"]:
            bh = client.get("/api/health", params={"city": "Bengaluru"})
            assert bh.status_code == 200
            assert bh.json()["city"] == "Bengaluru"
            ba = client.get(
                "/api/attribute",
                params={"lat": 12.97, "lon": 77.59, "city": "Bengaluru", "mode": "historical"},
            )
            assert ba.status_code == 200
            assert ba.json()["city"] == "Bengaluru"
            assert ba.json()["mass_residual_pct"] < 5.0
