"""Leak-free rolling-origin temporal and Leave-One-Station-Out spatial CV splitters."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TemporalFold:
    fold: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def rolling_origin_temporal_splits(
    timestamps: pd.Series | pd.DatetimeIndex,
    n_splits: int = 5,
    test_days: int = 30,
    embargo_hours: int = 48,
    min_train_days: int = 180,
) -> Iterator[tuple[np.ndarray, np.ndarray, TemporalFold]]:
    """Yield chronological (train_mask, test_mask, fold) with an explicit embargo gap.

    Never performs random shuffling on hourly air-quality series, preventing
    autocorrelation leakage across adjacent hours.
    """
    ts = pd.to_datetime(timestamps, utc=True)
    ts_min = ts.min()
    ts_max = ts.max()
    total_days = (ts_max - ts_min).total_seconds() / 86_400.0
    required_days = min_train_days + n_splits * test_days + (embargo_hours / 24.0)
    if total_days < required_days:
        raise ValueError(
            f"Series spans {total_days:.1f} days, less than required {required_days:.1f} days"
        )

    embargo = pd.Timedelta(hours=embargo_hours)
    test_span = pd.Timedelta(days=test_days)
    first_test_end = ts_max - pd.Timedelta(days=test_days * (n_splits - 1))

    for fold_idx in range(n_splits):
        test_end = first_test_end + pd.Timedelta(days=test_days * fold_idx)
        test_start = test_end - test_span
        train_end = test_start - embargo
        train_mask = np.asarray(ts < train_end, dtype=bool)
        test_mask = np.asarray((ts >= test_start) & (ts <= test_end), dtype=bool)
        yield (
            train_mask,
            test_mask,
            TemporalFold(
                fold=fold_idx + 1,
                train_start=ts_min,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
            ),
        )


def leave_one_station_out_splits(
    station_ids: pd.Series | np.ndarray,
) -> Iterator[tuple[np.ndarray, np.ndarray, str]]:
    """Yield (train_mask, test_mask, held_out_station_id) for LOSO spatial CV."""
    s_arr = np.asarray(station_ids).astype(str)
    for station_id in sorted(np.unique(s_arr)):
        test_mask = s_arr == station_id
        train_mask = ~test_mask
        yield train_mask, test_mask, str(station_id)
