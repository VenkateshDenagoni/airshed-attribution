"""Stress and fallback unit tests for missing sensors, mass balance, and edge cases."""

from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from backend.main import app
from ml.ingestion.load_priors import SECTORS
from ml.stage3_physics_bayes.dispersion_kernel import VectorizedDispersionModel
from ml.stage3_physics_bayes.map_assimilator import BayesianMAPAssimilator
from ml.stage4_surrogate.pmf_surrogate import POLICY_GROUPS
from ml.stage4_surrogate.scenario_engine import simulate_policy_scenario


def test_map_assimilator_handles_missing_half_sensors_and_zero_valid() -> None:
    grid_df = pd.DataFrame(
        [
            {"grid_id": "1_1", "ix": 1, "iy": 1, "midlong": 78.42, "midlat": 17.45, "sector": "road", "pm2_5_ug_s": 5e6},
            {"grid_id": "2_1", "ix": 2, "iy": 1, "midlong": 78.47, "midlat": 17.45, "sector": "dust", "pm2_5_ug_s": 3e6},
        ]
    )
    disp = VectorizedDispersionModel(grid_df, city="Hyderabad", kernel_calibration=1.0)
    assimilator = BayesianMAPAssimilator(disp)

    # 1. All sensors NaN -> falls back cleanly to physical prior (alpha = 1.0)
    D_empty = disp.transfer_matrix([17.45, 17.46], [78.44, 78.45], u_ms=2.0, v_ms=0.5, pblh_m=450.0)
    alpha_fb, cov_fb = assimilator.solve_map(D_empty, np.array([np.nan, np.nan]), np.array([15.0, 15.0]))
    assert np.allclose(alpha_fb, 1.0)
    assert np.all(np.isfinite(cov_fb))

    # 2. 50% sensors dropped out -> remaining stations solve smoothly with finite positive posterior
    y_partial = np.array([28.0, np.nan, 32.0, np.nan])
    D_4 = disp.transfer_matrix(
        [17.44, 17.45, 17.46, 17.47],
        [78.44, 78.45, 78.45, 78.46],
        u_ms=2.0,
        v_ms=0.5,
        pblh_m=450.0,
    )
    alpha_p, _ = assimilator.solve_map(D_4, y_partial, np.full(4, 16.0))
    assert alpha_p.shape == (len(SECTORS) + 1,)
    assert np.all(np.isfinite(alpha_p))
    assert np.all(alpha_p >= 0.05)


def test_scenario_zero_mitigation_returns_zero_aqi() -> None:
    base = {g: 8.0 for g in POLICY_GROUPS}
    zeros = {g: 0.0 for g in POLICY_GROUPS}
    res = simulate_policy_scenario(base, zeros)
    assert res.simulated_pm25 == 0.0
    assert res.simulated_aqi == 0
    assert res.simulated_category == "Good"


def test_chemical_tracer_priors_shift_road_and_industry() -> None:
    grid_df = pd.DataFrame(
        [
            {"grid_id": "1_1", "ix": 1, "iy": 1, "midlong": 78.42, "midlat": 17.45, "sector": "road", "pm2_5_ug_s": 5e6},
            {"grid_id": "2_1", "ix": 2, "iy": 1, "midlong": 78.47, "midlat": 17.45, "sector": "indheavy", "pm2_5_ug_s": 5e6},
        ]
    )
    disp = VectorizedDispersionModel(grid_df, city="Hyderabad", kernel_calibration=1.0)
    assimilator = BayesianMAPAssimilator(disp)
    D_2 = disp.transfer_matrix([17.45, 17.46], [78.44, 78.46], u_ms=2.0, v_ms=0.5, pblh_m=450.0)
    y_obs = np.array([30.0, 32.0])
    c_reg = np.array([15.0, 15.0])

    alpha_low, _ = assimilator.solve_map(D_2, y_obs, c_reg, no2_mean=8.0, so2_mean=4.0)
    alpha_high, _ = assimilator.solve_map(D_2, y_obs, c_reg, no2_mean=30.0, so2_mean=20.0)
    assert alpha_high[SECTORS.index("road")] > alpha_low[SECTORS.index("road")]
    assert alpha_high[SECTORS.index("indheavy")] > alpha_low[SECTORS.index("indheavy")]


def test_api_explicit_timestamp_and_edge_coordinate() -> None:
    with TestClient(app) as client:
        h = client.get("/api/health").json()
        ts = h["data_freshness_utc"]
        resp = client.get("/api/attribute", params={"lat": 17.20, "lon": 78.20, "timestamp": ts})
        assert resp.status_code == 200
        body = resp.json()
        assert body["mass_residual_pct"] < 5.0
        assert body["total_pm25_ug"] > 0.0
