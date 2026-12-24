"""Chang & Hanna atmospheric dispersion diagnostics and ML calibration metrics."""

from __future__ import annotations

import numpy as np


def _valid_pair_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(yt) & np.isfinite(yp)
    return yt[mask], yp[mask]


def factor_of_two(y_true: np.ndarray, y_pred: np.ndarray, min_true: float = 1e-6) -> float:
    """FAC2: fraction of pairs with 0.5 <= y_pred / y_true <= 2.0 (ideal = 1.0)."""
    yt, yp = _valid_pair_arrays(y_true, y_pred)
    pos = yt > min_true
    if not np.any(pos):
        return 0.0
    ratio = yp[pos] / yt[pos]
    return float(np.mean((ratio >= 0.5) & (ratio <= 2.0)))


def fractional_bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """FB: 2 * mean(O - P) / (mean(O) + mean(P)) (ideal = 0.0)."""
    yt, yp = _valid_pair_arrays(y_true, y_pred)
    if len(yt) == 0:
        return 0.0
    denom = float(np.mean(yt) + np.mean(yp))
    if abs(denom) < 1e-12:
        return 0.0
    return float(2.0 * (np.mean(yt) - np.mean(yp)) / denom)


def normalized_mean_square_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """NMSE: mean((O - P)^2) / (mean(O) * mean(P)) (ideal = 0.0)."""
    yt, yp = _valid_pair_arrays(y_true, y_pred)
    if len(yt) == 0:
        return 0.0
    denom = float(np.mean(yt) * np.mean(yp))
    if abs(denom) < 1e-12:
        return float("inf")
    return float(np.mean((yt - yp) ** 2) / denom)


def pearson_r(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Pearson correlation coefficient R."""
    yt, yp = _valid_pair_arrays(y_true, y_pred)
    if len(yt) < 2 or np.std(yt) < 1e-12 or np.std(yp) < 1e-12:
        return 0.0
    return float(np.corrcoef(yt, yp)[0, 1])


def index_of_agreement(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Willmott's Index of Agreement (IOA) in [0, 1] (ideal = 1.0)."""
    yt, yp = _valid_pair_arrays(y_true, y_pred)
    if len(yt) == 0:
        return 0.0
    o_bar = np.mean(yt)
    num = np.sum((yp - yt) ** 2)
    den = np.sum((np.abs(yp - o_bar) + np.abs(yt - o_bar)) ** 2)
    if den < 1e-12:
        return 1.0 if num < 1e-12 else 0.0
    return float(1.0 - num / den)


def r2_score_safe(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination R^2."""
    yt, yp = _valid_pair_arrays(y_true, y_pred)
    if len(yt) == 0:
        return 0.0
    ss_res = np.sum((yt - yp) ** 2)
    ss_tot = np.sum((yt - np.mean(yt)) ** 2)
    if ss_tot < 1e-12:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt, yp = _valid_pair_arrays(y_true, y_pred)
    if len(yt) == 0:
        return 0.0
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt, yp = _valid_pair_arrays(y_true, y_pred)
    if len(yt) == 0:
        return 0.0
    return float(np.mean(np.abs(yt - yp)))


def spike_f1(y_true_spike: np.ndarray, y_pred_spike: np.ndarray) -> float:
    """Binary F1 score for Stage 1 stuck/spike sensor fault detection."""
    yt = np.asarray(y_true_spike, dtype=bool)
    yp = np.asarray(y_pred_spike, dtype=bool)
    tp = int(np.sum(yt & yp))
    fp = int(np.sum(~yt & yp))
    fn = int(np.sum(yt & ~yp))
    denom = 2 * tp + fp + fn
    return float((2 * tp) / denom) if denom > 0 else 1.0


def interval_coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Empirical coverage fraction for credible intervals [lower, upper]."""
    yt = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    mask = np.isfinite(yt) & np.isfinite(lo) & np.isfinite(hi)
    if not np.any(mask):
        return 0.0
    return float(np.mean((yt[mask] >= lo[mask]) & (yt[mask] <= hi[mask])))


def chang_hanna_summary(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute the full Chang & Hanna + IOA + R^2 diagnostic suite."""
    return {
        "n": float(len(_valid_pair_arrays(y_true, y_pred)[0])),
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "r2": r2_score_safe(y_true, y_pred),
        "r": pearson_r(y_true, y_pred),
        "ioa": index_of_agreement(y_true, y_pred),
        "fac2": factor_of_two(y_true, y_pred),
        "fb": fractional_bias(y_true, y_pred),
        "abs_fb": abs(fractional_bias(y_true, y_pred)),
        "nmse": normalized_mean_square_error(y_true, y_pred),
    }
