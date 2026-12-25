"""Tests for multi-city config, Chang & Hanna metrics, and leak-free CV splitters."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from evaluation.metrics import (
    chang_hanna_summary,
    factor_of_two,
    fractional_bias,
    index_of_agreement,
    interval_coverage,
    spike_f1,
)
from evaluation.splitters import leave_one_station_out_splits, rolling_origin_temporal_splits
from ml.config import get_airshed_config


def test_airshed_config_multi_city() -> None:
    hyd = get_airshed_config("Hyderabad")
    blr = get_airshed_config("Bengaluru")
    del_ncr = get_airshed_config("Delhi NCR")
    assert hyd.ue_slug == "hyderabad"
    assert blr.ue_slug == "bengaluru"
    assert del_ncr.ue_slug == "delhi"
    assert del_ncr.matches_city_station("Noida")
    assert blr.upwind_bbox.min_lon < blr.city_bbox.min_lon
    with pytest.raises(ValueError):
        get_airshed_config("UnknownCity")


def test_chang_hanna_metrics_perfect_and_biased() -> None:
    y = np.array([10.0, 20.0, 40.0, 80.0])
    perfect = chang_hanna_summary(y, y)
    assert perfect["fac2"] == 1.0
    assert perfect["ioa"] == 1.0
    assert perfect["r2"] == 1.0
    assert perfect["abs_fb"] == 0.0

    # Double prediction sits right at FAC2 upper boundary (2.0) and negative FB
    assert factor_of_two(y, y * 2.0) == 1.0
    assert fractional_bias(y, y * 2.0) < 0.0
    assert index_of_agreement(y, y * 1.1) > 0.95


def test_spike_f1_and_interval_coverage() -> None:
    yt = np.array([False, True, True, False, True])
    yp = np.array([False, True, False, False, True])
    assert np.isclose(spike_f1(yt, yp), 0.8)

    y = np.array([10.0, 20.0, 30.0, 40.0])
    lo = np.array([8.0, 18.0, 35.0, 38.0])
    hi = np.array([12.0, 22.0, 40.0, 42.0])
    assert np.isclose(interval_coverage(y, lo, hi), 0.75)


def test_rolling_origin_enforces_embargo() -> None:
    ts = pd.date_range("2024-01-01", periods=300 * 24, freq="h", tz="UTC")
    folds = list(rolling_origin_temporal_splits(ts, n_splits=3, test_days=20, embargo_hours=48))
    assert len(folds) == 3
    for train_mask, test_mask, info in folds:
        assert not np.any(train_mask & test_mask)
        gap_hours = (ts[test_mask].min() - ts[train_mask].max()).total_seconds() / 3600.0
        assert gap_hours >= 48.0
        assert info.test_start > info.train_end


def test_loso_splits_cover_all_stations() -> None:
    stations = np.array(["s1", "s1", "s2", "s2", "s3"])
    splits = list(leave_one_station_out_splits(stations))
    assert [s[2] for s in splits] == ["s1", "s2", "s3"]
    for tr, te, sid in splits:
        assert np.all(stations[te] == sid)
        assert not np.any(stations[tr] == sid)
