"""Unit tests for Stage 3 diurnal profiles, dispersion kernel, and Bayesian MAP solver."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.ingestion.load_priors import SECTORS
from ml.stage3_physics_bayes.dispersion_kernel import (
    VectorizedDispersionModel,
    build_upwind_plume_geojson,
)
from ml.stage3_physics_bayes.diurnal_profiles import _WEEKLY_TABLE, get_sector_diurnal_factors
from ml.stage3_physics_bayes.map_assimilator import BayesianMAPAssimilator


def test_diurnal_profiles_preserve_weekly_mass() -> None:
    for sec in SECTORS:
        mat = _WEEKLY_TABLE[sec]
        assert mat.shape == (7, 24)
        assert np.all(mat > 0.0)
        assert np.isclose(np.mean(mat), 1.0, atol=1e-10)

    ts = pd.date_range("2026-06-01", periods=24, freq="h", tz="UTC")
    factors = get_sector_diurnal_factors(ts)
    assert factors.shape == (24, len(SECTORS))
    assert np.all(np.isfinite(factors))


def test_dispersion_kernel_responds_to_upwind_source() -> None:
    # Minimal 2-cell synthetic grid: cell A at west (78.40, 17.45), cell B at east (78.50, 17.45)
    rows = []
    for idx, (lon, sector, q) in enumerate(
        [(78.40, "road", 1e7), (78.50, "indheavy", 1e7)]
    ):
        rows.append(
            {
                "grid_id": f"0{idx}_01",
                "ix": idx + 1,
                "iy": 1,
                "midlong": lon,
                "midlat": 17.45,
                "sector": sector,
                "pm2_5_ug_s": q,
            }
        )
    grid_df = pd.DataFrame(rows)
    disp = VectorizedDispersionModel(grid_df, city="Hyderabad", kernel_calibration=1.0)

    # Receptor in center (78.45, 17.45) with westerly wind (u > 0 blows west -> east)
    d_west = disp.transfer_matrix([17.45], [78.45], u_ms=4.0, v_ms=0.0, pblh_m=500.0)[0]
    road_i = SECTORS.index("road")
    ind_i = SECTORS.index("indheavy")
    assert d_west[road_i] > d_west[ind_i] * 5.0


def test_upwind_plume_geojson_valid_polygon() -> None:
    feat = build_upwind_plume_geojson(lat=17.45, lon=78.45, u_ms=3.0, v_ms=0.0, pblh_m=600.0)
    assert feat["type"] == "Feature"
    coords = feat["geometry"]["coordinates"][0]
    assert coords[0] == coords[-1]
    # Upwind under westerly wind (u > 0) extends west (smaller longitude)
    lons = [pt[0] for pt in coords]
    assert min(lons) < 78.45

    curved = build_upwind_plume_geojson(
        lat=17.45,
        lon=78.45,
        u_ms=1.0,
        v_ms=2.5,
        pblh_m=500.0,
        wind_history_uv=[(3.0, 0.0), (2.2, 1.5), (1.4, 2.2), (1.0, 2.5)],
    )
    assert curved["properties"]["curved"] is True
    assert len(curved["properties"]["centerline"]) >= 10
    assert curved["geometry"]["coordinates"][0][0] == curved["geometry"]["coordinates"][0][-1]


def test_map_assimilator_recovers_clean_synthetic_multipliers() -> None:
    grid_df = pd.DataFrame(
        [
            {"grid_id": "1_1", "ix": 1, "iy": 1, "midlong": 78.42, "midlat": 17.45, "sector": "road", "pm2_5_ug_s": 5e6},
            {"grid_id": "2_1", "ix": 2, "iy": 1, "midlong": 78.46, "midlat": 17.47, "sector": "indlight", "pm2_5_ug_s": 5e6},
        ]
    )
    disp = VectorizedDispersionModel(grid_df, city="Hyderabad", kernel_calibration=1.0)
    assimilator = BayesianMAPAssimilator(disp, sigma_obs=0.2, sector_prior_std=3.0)

    rng = np.random.default_rng(0)
    lats = rng.uniform(17.41, 17.49, size=20)
    lons = rng.uniform(78.41, 78.49, size=20)
    D = disp.transfer_matrix(lats, lons, u_ms=2.5, v_ms=1.0, pblh_m=450.0)
    alpha_true = np.ones(len(SECTORS) + 1)
    alpha_true[SECTORS.index("road")] = 2.0
    alpha_true[SECTORS.index("indlight")] = 0.6
    alpha_true[-1] = 1.2
    c_reg = np.full(20, 15.0)
    y = D @ alpha_true[:-1] + alpha_true[-1] * c_reg

    alpha_hat, cov = assimilator.solve_map(D, y, c_reg, prior_std_override=3.0)
    assert np.isclose(alpha_hat[SECTORS.index("road")], 2.0, atol=0.15)
    assert np.isclose(alpha_hat[SECTORS.index("indlight")], 0.6, atol=0.15)
    assert np.isclose(alpha_hat[-1], 1.2, atol=0.05)
    assert cov.shape == (len(SECTORS) + 1, len(SECTORS) + 1)
