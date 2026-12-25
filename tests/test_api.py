"""API integration tests for /api/health, /api/attribute, /api/simulate, /api/india, and <500 ms latency."""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta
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
        assert attr["driver_mode"] == "tree_shap"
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
        assert len(body["cities"]) >= 9
        assert len(body["point_sources"]) > 0
        assert len(body["firms_fires"]) > 0
        assert any("co" in st and "ozone" in st and "nh3" in st for st in body["stations"][:25])


def test_live_cache_path_and_multicity_switching(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AIRSHED_DISABLE_POLLER", "1")
    with TestClient(app) as client:
        engine = app.state.engine
        orig_cache = engine._ttl_cache
        engine._ttl_cache = SQLiteTTLCache(db_path=tmp_path / "test_live_cache.sqlite")
        try:
            now_h = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
            past_winds_hyd = [
                {
                    "timestamp_utc": (now_h - timedelta(hours=23 - k)).isoformat(),
                    "u_wind": 2.0 + 0.08 * k,
                    "v_wind": -1.4 + 0.1 * k,
                    "wind_speed_10m": 2.5,
                    "pblh_m": 620.0,
                    "temperature_2m": 27.5,
                    "relative_humidity_2m": 58.0,
                    "precipitation": 0.0,
                }
                for k in range(24)
            ]
            aq_hyd = [
                {
                    "timestamp_utc": (now_h - timedelta(hours=23 - k)).isoformat(),
                    "pm2_5": 42.0 + 0.5 * (k % 6),
                    "dust": 9.0,
                    "no2": 22.0,
                    "so2": 8.0,
                }
                for k in range(24)
            ]
            engine._ttl_cache.set("openmeteo_past_winds:17.45:78.45:1", past_winds_hyd)
            engine._ttl_cache.set("openmeteo_aq:17.45:78.45:1", aq_hyd)
            engine._ttl_cache.set("openmeteo_past_winds:28.61:77.21:1", past_winds_hyd)
            engine._ttl_cache.set("openmeteo_aq:28.61:77.21:1", aq_hyd)
            engine._ttl_cache.set("openmeteo_past_winds:22.57:88.36:1", past_winds_hyd)
            engine._ttl_cache.set("openmeteo_aq:22.57:88.36:1", aq_hyd)
            engine._ttl_cache.set(
                "india_env_grid:6x6",
                {
                    "wind_grid": {"lats": [8.0, 34.5], "lons": [69.0, 95.0], "u": [1.5] * 4, "v": [-0.8] * 4},
                    "cams_points": [{"lat": 20.0, "lon": 78.0, "pm2_5": 40.0, "dust": 8.0}],
                    "history": [
                        {
                            "timestamp_utc": (now_h - timedelta(hours=23 - k)).isoformat(),
                            "u": [1.5] * 4,
                            "v": [-0.8] * 4,
                            "pm2_5": [38.0 + 0.5 * (k % 5)] * 4,
                            "dust": [8.0] * 4,
                        }
                        for k in range(24)
                    ],
                },
            )

            # Seed multi-hour SQLite history so live Stage 1 DAE & -6h timeline replay both run
            hyd_hist_ticks = []
            for k in range(10):
                ts_k = (now_h - timedelta(hours=k)).isoformat()
                for sid, pm_base in (("site_275", 46.0), ("site_294", 51.0), ("site_262", 44.0), ("site_199", 48.0)):
                    hyd_hist_ticks.append(
                        {
                            "station_id": sid,
                            "city": "Hyderabad",
                            "timestamp_utc": ts_k,
                            "pm2_5": pm_base + k * 0.8 if not (sid == "site_262" and k == 0) else 250.0,
                            "pm10": 85.0,
                            "no2": 24.0,
                            "so2": 9.0,
                        }
                    )
            engine._ttl_cache.record_live_history(hyd_hist_ticks)

            # All-India CPCB station cache populated + -6h India overview timeline query
            ind_resp = client.get("/api/india")
            assert ind_resp.status_code == 200
            assert "wind_grid" in ind_resp.json()
            ind6_resp = client.get("/api/india", params={"hours_ago": 6})
            assert ind6_resp.status_code == 200
            assert ind6_resp.json()["hours_ago"] == 6

            t0 = time.perf_counter()
            live_resp = client.get(
                "/api/attribute",
                params={"lat": 17.45, "lon": 78.45, "mode": "live"},
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert live_resp.status_code == 200
            live_body = live_resp.json()
            assert live_body["data_mode"] == "live"
            assert live_body["resolution_tier"] == "airshed_0.01deg"
            assert live_body["driver_mode"] == "tree_shap"
            assert live_body["upwind_plume_geojson"]["properties"]["curved"] is True
            assert "recommended_action" in live_body["advisory"]
            assert live_body["mass_residual_pct"] < 5.0
            assert elapsed_ms < 500.0

            # Timeline scrubber offset (hours_ago=6)
            t6 = client.get(
                "/api/attribute",
                params={"lat": 17.45, "lon": 78.45, "mode": "live", "hours_ago": 6},
            )
            assert t6.status_code == 200
            assert t6.json()["hours_ago"] == 6

            # Stage 4 surrogate coupled policy simulation on trained Hyderabad live attribution
            hyd_sim = client.post(
                "/api/simulate",
                json={
                    "lat": 17.45,
                    "lon": 78.45,
                    "city": "Hyderabad",
                    "timestamp_utc": live_body["timestamp_utc"],
                    "multipliers": {"transport": 0.5, "industry": 0.6},
                },
            )
            assert hyd_sim.status_code == 200
            hyd_s_body = hyd_sim.json()
            assert hyd_s_body["model_mode"] == "stage4_surrogate_coupled"
            assert hyd_s_body["simulated_pm25"] < hyd_s_body["baseline_pm25"]

            # Delhi NCR is now a trained 0.01 deg high-resolution airshed
            delhi_resp = client.get(
                "/api/attribute",
                params={"lat": 28.6139, "lon": 77.2090, "mode": "live"},
            )
            assert delhi_resp.status_code == 200
            delhi_body = delhi_resp.json()
            assert delhi_body["city"] == "Delhi NCR"
            assert delhi_body["resolution_tier"] == "airshed_0.01deg"
            assert delhi_body["driver_mode"] == "tree_shap"
            assert delhi_body["total_pm25_ug"] > 0.0
            assert delhi_body["mass_residual_pct"] < 5.0
            assert "pm2_5" in delhi_body["ambient_readings"]
            assert len(delhi_body["sankey_links"]) >= 3

            # Verify simulation works seamlessly on Delhi NCR matching baseline
            delhi_sim = client.post(
                "/api/simulate",
                json={
                    "lat": delhi_body["lat"],
                    "lon": delhi_body["lon"],
                    "city": "Delhi NCR",
                    "timestamp_utc": delhi_body["timestamp_utc"],
                    "multipliers": {"transport": 0.5},
                },
            )
            assert delhi_sim.status_code == 200
            assert abs(delhi_sim.json()["baseline_pm25"] - delhi_body["total_pm25_ug"]) < 0.25

            # Untrained India fallback check: Pune uses national_live_hybrid
            pune_resp = client.get(
                "/api/attribute",
                params={"lat": 18.5204, "lon": 73.8567, "mode": "live"},
            )
            assert pune_resp.status_code == 200
            pune_body = pune_resp.json()
            assert pune_body["resolution_tier"] == "national_live_hybrid"
            assert pune_body["driver_mode"] == "cams_weather_heuristic"
            assert 0.0 <= pune_body["mass_residual_pct"] < 60.0

            # Kolkata should snap cleanly to "Kolkata" rather than an off-axis nearby station name
            kol_resp = client.get(
                "/api/attribute",
                params={"lat": 22.5726, "lon": 88.3639, "mode": "live"},
            )
            assert kol_resp.status_code == 200
            kol_body = kol_resp.json()
            assert kol_body["city"] == "Kolkata"
            assert kol_body["driver_mode"] == "tree_shap"
            assert kol_body["mass_residual_pct"] < 5.0
            assert abs(sum(kol_body["sector_shares_ug"].values()) - kol_body["total_pm25_ug"]) < 0.25

            # Cold /api/simulate for Pune stays in national mode
            engine._cov_cache.clear()
            cold_pune_sim = client.post(
                "/api/simulate",
                json={
                    "lat": 18.5204,
                    "lon": 73.8567,
                    "timestamp_utc": pune_body["timestamp_utc"],
                    "multipliers": {"transport": 0.4, "industry": 0.5},
                },
            )
            assert cold_pune_sim.status_code == 200
            cold_sim = cold_pune_sim.json()
            assert abs(cold_sim["baseline_pm25"] - pune_body["total_pm25_ug"]) < 0.25
            assert cold_sim["simulated_pm25"] < cold_sim["baseline_pm25"]
        finally:
            engine._ttl_cache = orig_cache

        # Verify all additional built megacities cleanly
        h = client.get("/api/health").json()
        assert h["artifacts_loaded"]["stage1_dae"] is True
        assert h["artifacts_loaded"]["stage2_regional"] is True
        for c_name in h["trained_cities"]:
            if c_name == "Hyderabad":
                continue
            ch = client.get("/api/health", params={"city": c_name})
            assert ch.status_code == 200
            ch_body = ch.json()
            assert ch_body["city"] == c_name
            ca = client.get(
                "/api/attribute",
                params={
                    "lat": ch_body["center_lat"],
                    "lon": ch_body["center_lon"],
                    "city": c_name,
                    "mode": "historical",
                },
            )
            assert ca.status_code == 200
            assert ca.json()["city"] == c_name
            assert ca.json()["mass_residual_pct"] < 5.0
