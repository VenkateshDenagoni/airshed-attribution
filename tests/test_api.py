"""API integration tests for /api/health, /api/attribute, /api/simulate, and <500 ms latency."""

from __future__ import annotations

import time

from fastapi.testclient import TestClient

from backend.main import app


def test_health_attribute_and_simulate_end_to_end() -> None:
    with TestClient(app) as client:
        # 1. /api/health
        h_resp = client.get("/api/health")
        assert h_resp.status_code == 200
        h = h_resp.json()
        assert h["status"] == "ok"
        assert h["grid_cells"] == 3600
        assert h["station_count"] == 14
        assert h["artifacts_loaded"]["airshed_grid"] is True
        assert h["artifacts_loaded"]["stage4_surrogate"] is True
        assert h["artifacts_loaded"]["stage5_shap"] is True

        # 2. /api/attribute latency & mass-conservation check (warmed-up single click)
        t0 = time.perf_counter()
        a_resp = client.get("/api/attribute", params={"lat": 17.45, "lon": 78.45})
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert a_resp.status_code == 200
        attr = a_resp.json()
        assert attr["mass_residual_pct"] < 5.0
        assert elapsed_ms < 500.0, f"/api/attribute took {elapsed_ms:.1f} ms (> 500 ms)"
        assert attr["upwind_plume_geojson"]["type"] == "Feature"
        assert len(attr["sankey_nodes"]) >= 5
        assert len(attr["sankey_links"]) >= 4
        assert len(attr["shap_drivers"]) == 8

        # Check Sankey conservation: source shares sum roughly to total_pm25_ug
        src_sum = sum(attr["sector_shares_ug"].values())
        assert abs(src_sum - attr["total_pm25_ug"]) < 0.2

        # 3. /api/simulate mitigation scenario
        s_resp = client.post(
            "/api/simulate",
            json={
                "lat": 17.45,
                "lon": 78.45,
                "multipliers": {"transport": 0.4, "dust": 0.5, "waste": 0.2},
            },
        )
        assert s_resp.status_code == 200
        sim = s_resp.json()
        assert sim["simulated_pm25"] < sim["baseline_pm25"]
        assert sim["delta_pm25"] < 0.0
        assert sim["inference_ms"] < 500.0
