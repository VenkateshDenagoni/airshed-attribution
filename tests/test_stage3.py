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


def test_dispersion_stability_rain_and_causal_firms() -> None:
    grid_df = pd.DataFrame(
        [
            {"grid_id": "1_1", "ix": 1, "iy": 1, "midlong": 78.42, "midlat": 17.45, "sector": "road", "pm2_5_ug_s": 5e6},
            {"grid_id": "2_1", "ix": 2, "iy": 1, "midlong": 78.43, "midlat": 17.45, "sector": "dust", "pm2_5_ug_s": 5e6},
        ]
    )
    firms_df = pd.DataFrame(
        [
            {"latitude": 17.45, "longitude": 78.42, "frp": 40.0, "acq_date": "2026-12-20", "acq_time": "0800", "confidence": "high"},
            {"latitude": 17.45, "longitude": 78.43, "frp": 60.0, "acq_date": "2026-12-22", "acq_time": "0800", "confidence": "high"},
        ]
    )
    disp = VectorizedDispersionModel(grid_df, firms_df=firms_df, city="Hyderabad", kernel_calibration=1.0)
    t_eval = pd.Timestamp("2026-12-20T10:00:00+00:00")

    # Rain washes out total concentration and suppresses fugitive dust
    d_dry = disp.transfer_matrix([17.45], [78.45], u_ms=2.5, v_ms=0.0, pblh_m=500.0, timestamp_utc=t_eval, precip_mm_h=0.0)[0]
    d_rain = disp.transfer_matrix([17.45], [78.45], u_ms=2.5, v_ms=0.0, pblh_m=500.0, timestamp_utc=t_eval, precip_mm_h=8.0)[0]
    assert d_rain[SECTORS.index("dust")] < 0.1 * d_dry[SECTORS.index("dust")]
    assert d_rain[SECTORS.index("road")] < d_dry[SECTORS.index("road")]

    # Causal FIRMS check: before fires -> 0; first fire active -> >0; both fires > first; >96h stale -> 0
    disp_fire_only = VectorizedDispersionModel(
        grid_df[grid_df["sector"] == "road"].assign(pm2_5_ug_s=0.0),
        firms_df=firms_df,
        city="Hyderabad",
        kernel_calibration=1.0,
    )
    w_idx = SECTORS.index("waste")
    before_all = disp_fire_only.transfer_matrix([17.45], [78.45], 2.5, 0.0, 500.0, target_ts_utc="2026-12-19T12:00:00+00:00")[0][w_idx]
    mid_active = disp_fire_only.transfer_matrix([17.45], [78.45], 2.5, 0.0, 500.0, target_ts_utc="2026-12-20T10:00:00+00:00")[0][w_idx]
    both_active = disp_fire_only.transfer_matrix([17.45], [78.45], 2.5, 0.0, 500.0, target_ts_utc="2026-12-22T10:00:00+00:00")[0][w_idx]
    stale_after = disp_fire_only.transfer_matrix([17.45], [78.45], 2.5, 0.0, 500.0, target_ts_utc="2026-12-28T10:00:00+00:00")[0][w_idx]
    assert before_all == 0.0
    assert stale_after == 0.0
    assert both_active > mid_active > 0.0

    # Stability contrast: convective mixing dilutes center plume vs shallow stable inversion
    d_conv = disp.transfer_matrix([17.45], [78.45], 1.5, 0.0, 1200.0, shortwave_radiation_wm2=750.0)[0]
    d_inv = disp.transfer_matrix([17.45], [78.45], 1.5, 0.0, 180.0, shortwave_radiation_wm2=0.0)[0]
    assert d_inv[SECTORS.index("road")] > d_conv[SECTORS.index("road")]


def test_stage35_kriging_and_multi_tracer_priors() -> None:
    from ml.stage3_physics_bayes.map_assimilator import SpatialResidualKriging

    grid_df = pd.DataFrame(
        [
            {"grid_id": "1_1", "ix": 1, "iy": 1, "midlong": 78.42, "midlat": 17.45, "sector": "cook", "pm2_5_ug_s": 4e6},
            {"grid_id": "2_1", "ix": 2, "iy": 1, "midlong": 78.44, "midlat": 17.46, "sector": "dust", "pm2_5_ug_s": 4e6},
        ]
    )
    disp = VectorizedDispersionModel(grid_df, city="Hyderabad", kernel_calibration=1.0)
    assimilator = BayesianMAPAssimilator(disp)
    D2 = disp.transfer_matrix([17.45, 17.46], [78.45, 78.47], 2.0, 0.5, 450.0)
    a_coarse, _ = assimilator.solve_map(D2, np.array([60.0, 62.0]), 20.0, pm10_mean=210.0, pm25_mean=55.0)
    a_fine, _ = assimilator.solve_map(D2, np.array([60.0, 62.0]), 20.0, pm10_mean=95.0, pm25_mean=75.0, co_mean=2.4)
    assert a_coarse[SECTORS.index("dust")] > a_fine[SECTORS.index("dust")]
    assert a_fine[SECTORS.index("cook")] > a_coarse[SECTORS.index("cook")]

    kriger = SpatialResidualKriging(range_km=10.0, shrinkage=0.9, ref_lat=17.45, ref_lon=78.45)
    kriger.fit_from_residuals(np.array([17.44, 17.46, 17.50]), np.array([78.44, 78.46, 78.50]), np.array([8.0, 6.0, -4.0]))
    e_near, std_near = kriger.predict(17.445, 78.445)
    _, std_far = kriger.predict(17.58, 78.58)
    assert -4.0 <= e_near <= 8.0 and e_near > 2.0
    assert std_far > std_near >= 0.0
