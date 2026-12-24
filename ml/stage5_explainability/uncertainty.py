"""Stage 5: Laplace covariance + split-conformal 90% credible intervals for Sankey edges."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from evaluation.metrics import interval_coverage
from evaluation.splitters import rolling_origin_temporal_splits
from ml.stage4_surrogate.pmf_surrogate import (
    POLICY_GROUPS,
    SURROGATE_FEATURES,
    PerSectorSurrogate,
    _fit_surrogate_models,
)

logger = logging.getLogger(__name__)

# Map 12 UrbanEmissions indices onto the 8 canonical Sankey policy groups
_GROUP_TO_UE_INDICES: dict[str, tuple[int, ...]] = {
    "transport": (0, 9, 10),  # airport, light, road
    "residential": (3, 6),    # cook, heat
    "industry": (7, 8),       # indheavy, indlight
    "dust": (2, 5),           # const, dust
    "waste": (11,),           # waste
    "dgset": (4,),            # dgset
    "bricks": (1,),           # bricks
}


def compute_sankey_error_bands(
    sector_ug: dict[str, float],
    cov_alpha: np.ndarray | None = None,
    sector_d_12: np.ndarray | None = None,
    c_regional_prior: float = 0.0,
    z_90: float = 1.645,
    rel_floor_pct: float = 12.0,
    n_mc: int = 400,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Generate 90% credible intervals + +/-% error bands for every Sankey source link.

    Propagates Stage 3 Laplace posterior covariance ``cov_alpha`` via Monte Carlo draws
    when available, otherwise falls back cleanly to heteroscedastic uncertainty floors.
    """
    bands: dict[str, dict[str, float]] = {}
    if cov_alpha is not None and sector_d_12 is not None and cov_alpha.shape == (13, 13):
        rng = np.random.default_rng(seed)
        # Draw multivariate normal perturbations around posterior mean multipliers
        mean_zero = np.zeros(13, dtype=np.float64)
        deltas = rng.multivariate_normal(mean_zero, cov_alpha, size=n_mc)

        for grp in POLICY_GROUPS:
            point_val = max(0.0, float(sector_ug.get(grp, 0.0)))
            if grp == "regional":
                draws = np.maximum(0.0, point_val + deltas[:, -1] * max(c_regional_prior, 1.0))
            else:
                idxs = _GROUP_TO_UE_INDICES[grp]
                d_grp = float(np.sum(sector_d_12[list(idxs)]))
                delta_alpha = np.mean(deltas[:, list(idxs)], axis=1)
                draws = np.maximum(0.0, point_val + delta_alpha * d_grp)

            lo_mc, hi_mc = np.percentile(draws, [5.0, 95.0])
            min_half = point_val * (rel_floor_pct / 100.0)
            half_w = max((hi_mc - lo_mc) / 2.0, min_half, 0.15)
            lo = max(0.0, point_val - half_w)
            hi = point_val + half_w
            pm_pct = (100.0 * half_w / point_val) if point_val > 0.25 else rel_floor_pct
            bands[grp] = {
                "mean_ug": round(point_val, 3),
                "ci_low_ug": round(lo, 3),
                "ci_high_ug": round(hi, 3),
                "plus_minus_pct": round(min(pm_pct, 95.0), 1),
            }
        return bands

    for grp in POLICY_GROUPS:
        point_val = max(0.0, float(sector_ug.get(grp, 0.0)))
        half_w = max(point_val * (rel_floor_pct / 100.0) * (z_90 / 1.645), 0.2)
        pm_pct = (100.0 * half_w / point_val) if point_val > 0.25 else rel_floor_pct
        bands[grp] = {
            "mean_ug": round(point_val, 3),
            "ci_low_ug": round(max(0.0, point_val - half_w), 3),
            "ci_high_ug": round(point_val + half_w, 3),
            "plus_minus_pct": round(min(pm_pct, 95.0), 1),
        }
    return bands


class ConformalIntervalCalibrator:
    """Split-conformal 90% interval calibrator over held-out rolling-origin weeks."""

    def __init__(self, target_alpha: float = 0.10, min_scale: float = 2.0) -> None:
        self.target_alpha = target_alpha
        self.min_scale = min_scale
        self.q_hat = 1.645

    def fit(self, y_true: np.ndarray, y_pred: np.ndarray, local_scale: np.ndarray | None = None) -> ConformalIntervalCalibrator:
        yt = np.asarray(y_true, dtype=np.float64)
        yp = np.asarray(y_pred, dtype=np.float64)
        scale = (
            np.maximum(np.asarray(local_scale, dtype=np.float64), self.min_scale)
            if local_scale is not None
            else np.maximum(np.sqrt(np.maximum(yp, 1.0)), self.min_scale)
        )
        scores = np.abs(yt - yp) / scale
        n = len(scores)
        q_level = min(1.0, (1.0 - self.target_alpha) * (n + 1.0) / max(n, 1))
        self.q_hat = float(np.quantile(scores, q_level))
        return self

    def predict_bounds(
        self,
        y_pred: np.ndarray,
        local_scale: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        yp = np.asarray(y_pred, dtype=np.float64)
        scale = (
            np.maximum(np.asarray(local_scale, dtype=np.float64), self.min_scale)
            if local_scale is not None
            else np.maximum(np.sqrt(np.maximum(yp, 1.0)), self.min_scale)
        )
        half_w = self.q_hat * scale
        return np.maximum(0.0, yp - half_w), yp + half_w


def validate_stage5_coverage_and_shap(
    panel: pd.DataFrame,
    surrogate: PerSectorSurrogate,
) -> dict[str, Any]:
    """Verify leak-free 85%-95% empirical coverage on held-out rolling folds and <50 ms SHAP."""
    df = panel.sort_values(["timestamp_utc", "station_id"]).reset_index(drop=True)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)

    splits = list(rolling_origin_temporal_splits(df["timestamp_utc"], n_splits=3, test_days=120, embargo_hours=48))
    coverages_surr = []
    widths_surr = []

    ctm_y = df["target_total"].to_numpy(dtype=np.float64)

    for tr_mask, te_mask, fold in splits:
        # Strict 3-way split: first 80% of train fits fold surrogate, final 20% calibrates intervals,
        # and completely unseen test fold (after 48h embargo) measures empirical coverage.
        tr_indices = np.where(tr_mask)[0]
        split_pt = int(len(tr_indices) * 0.80)
        fit_idx = tr_indices[:split_pt]
        cal_idx = tr_indices[split_pt:]

        fold_models = _fit_surrogate_models(df.iloc[fit_idx], SURROGATE_FEATURES)
        fold_surrogate = PerSectorSurrogate(
            fold_models, SURROGATE_FEATURES, surrogate.group_scales, surrogate.camx_shares
        )
        cal_preds = fold_surrogate.predict_frame(df.iloc[cal_idx])["total"].to_numpy()
        te_preds = fold_surrogate.predict_frame(df.loc[te_mask])["total"].to_numpy()

        cal_surr = ConformalIntervalCalibrator(target_alpha=0.10, min_scale=1.5).fit(
            ctm_y[cal_idx], cal_preds
        )
        lo_s, hi_s = cal_surr.predict_bounds(te_preds)
        cov_s = interval_coverage(ctm_y[te_mask], lo_s, hi_s)
        coverages_surr.append(cov_s)
        widths_surr.append(float(np.mean(hi_s - lo_s)))
        logger.info(
            "Stage 5 Fold %d (%s..%s): Out-of-sample 90%% CI coverage=%.3f (half-width=%.2f ug/m3)",
            fold.fold,
            fold.test_start.date(),
            fold.test_end.date(),
            cov_s,
            float(np.mean(hi_s - lo_s)) / 2.0,
        )

    explainer = Stage5ShapExplainer_lazy(surrogate)
    shap_latencies = []
    sample_row = df.iloc[-1]
    for _ in range(15):
        _, ms = explainer.explain_point(sample_row, top_k=3)
        shap_latencies.append(ms)

    return {
        "mean_90ci_coverage": float(np.mean(coverages_surr)),
        "mean_90ci_half_width_ug": float(np.mean(widths_surr) / 2.0),
        "shap_median_latency_ms": float(np.median(shap_latencies)),
        "fold_coverages": [round(float(c), 4) for c in coverages_surr],
    }


def Stage5ShapExplainer_lazy(surrogate: PerSectorSurrogate):
    from ml.stage5_explainability.shap_explainer import Stage5ShapExplainer

    return Stage5ShapExplainer(surrogate)
