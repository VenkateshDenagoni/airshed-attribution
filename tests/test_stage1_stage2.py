"""Unit tests for Stage 1 Attention-DAE and Stage 2 back-trajectory + CWT helpers."""

from __future__ import annotations

import numpy as np
import torch

from ml.stage1_denoiser.dae_model import (
    SensorAttentionDAE,
    detect_physical_faults,
    detect_stuck_flatlines,
)
from ml.stage2_background.back_trajectory import CWTGrid, compute_back_trajectories, wind_to_uv


def test_stage1_dae_parameter_budget_and_shapes() -> None:
    model = SensorAttentionDAE(in_features=16, n_stations=14, n_tokens=13, center_idx=6, d_model=40, n_heads=4, d_ff=80)
    assert model.parameter_count() < 50_000
    x = torch.randn(8, 13, 16)
    st_idx = torch.zeros(8, dtype=torch.long)
    lin_anc = torch.zeros(8)
    pm_hat, spike_logit = model(x, st_idx, lin_anc)
    assert pm_hat.shape == (8,)
    assert spike_logit.shape == (8,)


def test_stage1_fault_and_flatline_detection() -> None:
    vals = np.array([25.0, 26.0, 30.0, 30.0, 30.0, 30.0, 30.0, 30.0, 800.0, -2.0])
    stuck = detect_stuck_flatlines(vals, min_run=6)
    assert np.array_equal(stuck, np.array([False, False, True, True, True, True, True, True, False, False]))
    faults = detect_physical_faults(vals)
    assert faults[-2] and faults[-1] and faults[2] and not faults[0]


def test_back_trajectory_moves_upwind() -> None:
    # Pure westerly wind (from 270 deg, blowing eastward u > 0, v ~ 0)
    u, v = wind_to_uv(np.full(10, 5.0), np.full(10, 270.0))
    assert np.all(u > 4.9)
    assert np.allclose(v, 0.0, atol=1e-6)
    lats, lons = compute_back_trajectories(u, v, start_lat=17.45, start_lon=78.45, horizon_hours=6)
    assert lats.shape == (10, 6)
    # Upwind source lies west (smaller longitude)
    assert np.all(lons[:, -1] < 78.45)


def test_cwt_grid_fit_and_transform() -> None:
    traj_lats = np.full((20, 4), 17.45, dtype=np.float32)
    traj_lons = np.full((20, 4), 78.45, dtype=np.float32)
    conc = np.full(20, 40.0)
    cwt = CWTGrid(center_lat=17.45, center_lon=78.45).fit(traj_lats, traj_lons, conc)
    out = cwt.transform(traj_lats[:5], traj_lons[:5])
    assert len(out) == 5
    assert np.allclose(out["cwt_mean_48h"], 40.0, atol=1e-4)
