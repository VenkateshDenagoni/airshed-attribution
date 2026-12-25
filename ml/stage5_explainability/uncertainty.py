"""Stage 5: Laplace covariance + split-conformal 90% credible intervals for Sankey edges."""

from __future__ import annotations

import logging
import math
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

_REGIME_SCALE: dict[str, float] = {
    "monsoon": 0.95,
    "normal": 1.00,
    "winter_inversion": 1.12,
}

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
    krige_std_ug: float = 0.0,
    regime: str = "normal",
    z_90: float = 1.645,
    rel_floor_pct: float = 12.0,
) -> dict[str, dict[str, float]]:
    """Generate deterministic analytical 90% credible intervals + +/-% error bands."""
    bands: dict[str, dict[str, float]] = {}
    k_reg = _REGIME_SCALE.get(str(regime), 1.0)
    tot_pos = max(sum(max(0.0, float(sector_ug.get(g, 0.0))) for g in POLICY_GROUPS), 1e-6)

    if cov_alpha is not None and sector_d_12 is not None and cov_alpha.shape == (13, 13):
        cov_clean = np.asarray(cov_alpha, dtype=np.float64)
        for grp in POLICY_GROUPS:
            point_val = max(0.0, float(sector_ug.get(grp, 0.0)))
            w = np.zeros(13, dtype=np.float64)
            if grp == "regional":
                w[-1] = max(float(c_regional_prior), 1.0)
            else:
                idxs = _GROUP_TO_UE_INDICES[grp]
                w[list(idxs)] = np.asarray(sector_d_12, dtype=np.float64)[list(idxs)]

            var_lap = max(0.0, float(w @ cov_clean @ w))
            var_krige = ((point_val / tot_pos) * max(float(krige_std_ug), 0.0)) ** 2
            sigma_grp = math.sqrt(var_lap + var_krige)

            if point_val > 0.25:
                sig_log = float(
                    np.clip(
                        (k_reg * z_90 * sigma_grp) / (point_val + 1.5),
                        rel_floor_pct / 100.0,
                        0.85,
                    )
                )
                lo = max(0.0, point_val * math.exp(-sig_log))
                hi = point_val * math.exp(sig_log)
                half_w = max((hi - lo) / 2.0, point_val * (rel_floor_pct / 100.0), 0.15)
                lo = max(0.0, point_val - half_w)
                hi = point_val + half_w
                pm_pct = 100.0 * half_w / point_val
            else:
                half_w = max(k_reg * z_90 * sigma_grp * 0.5, 0.15)
                lo = max(0.0, point_val - half_w)
                hi = point_val + half_w
                pm_pct = rel_floor_pct

            bands[grp] = {
                "mean_ug": round(point_val, 3),
                "ci_low_ug": round(lo, 3),
                "ci_high_ug": round(hi, 3),
                "plus_minus_pct": round(min(pm_pct, 95.0), 1),
            }
        return bands

    for grp in POLICY_GROUPS:
        point_val = max(0.0, float(sector_ug.get(grp, 0.0)))
        half_w = max(point_val * (rel_floor_pct / 100.0) * (z_90 / 1.645) * k_reg, 0.2)
        pm_pct = (100.0 * half_w / point_val) if point_val > 0.25 else rel_floor_pct
        bands[grp] = {
            "mean_ug": round(point_val, 3),
            "ci_low_ug": round(max(0.0, point_val - half_w), 3),
            "ci_high_ug": round(point_val + half_w, 3),
            "plus_minus_pct": round(min(pm_pct, 95.0), 1),
        }
    return bands


class ConformalIntervalCalibrator:
    """Regime-conditioned stabilized log-conformal 90% interval calibrator."""

    def __init__(self, target_alpha: float = 0.10, min_scale: float = 2.0, c0: float = 5.0) -> None:
        self.target_alpha = target_alpha
        self.min_scale = min_scale
        self.c0 = float(c0)
        self.q_hat = 1.645
        self.q_by_regime: dict[str, float] = {}

    def _norm_sigma(self, yp: np.ndarray, local_scale: np.ndarray | None) -> np.ndarray:
        raw_scale = (
            np.maximum(np.asarray(local_scale, dtype=np.float64), self.min_scale)
            if local_scale is not None
            else np.maximum(np.sqrt(np.maximum(yp, 1.0)), self.min_scale)
        )
        return np.clip(raw_scale / (np.maximum(yp, 0.0) + self.c0), 0.08, 0.65)

    def fit(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        local_scale: np.ndarray | None = None,
        regimes: np.ndarray | None = None,
    ) -> ConformalIntervalCalibrator:
        yt = np.maximum(np.asarray(y_true, dtype=np.float64), 0.0)
        yp = np.maximum(np.asarray(y_pred, dtype=np.float64), 0.0)
        sig = self._norm_sigma(yp, local_scale)
        scores = np.abs(np.log(yt + self.c0) - np.log(yp + self.c0)) / sig
        n = len(scores)
        q_level = min(1.0, (1.0 - self.target_alpha) * (n + 1.0) / max(n, 1))
        self.q_hat = float(np.quantile(scores, q_level))

        self.q_by_regime = {}
        if regimes is not None:
            reg_arr = np.asarray(regimes, dtype=str)
            for reg_name in np.unique(reg_arr):
                m = reg_arr == reg_name
                n_r = int(np.sum(m))
                if n_r >= 30:
                    ql_r = min(1.0, (1.0 - self.target_alpha) * (n_r + 1.0) / n_r)
                    self.q_by_regime[str(reg_name)] = float(np.quantile(scores[m], ql_r))
        return self

    def predict_bounds(
        self,
        y_pred: np.ndarray,
        local_scale: np.ndarray | None = None,
        regimes: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        yp = np.maximum(np.asarray(y_pred, dtype=np.float64), 0.0)
        sig = self._norm_sigma(yp, local_scale)
        if regimes is not None and self.q_by_regime:
            reg_arr = np.asarray(regimes, dtype=str)
            q_vec = np.array([self.q_by_regime.get(r, self.q_hat) for r in reg_arr], dtype=np.float64)
        else:
            q_vec = np.full(len(yp), self.q_hat, dtype=np.float64)
        delta_log = np.clip(q_vec * sig, 0.0, 2.5)
        lo = np.maximum(0.0, (yp + self.c0) * np.exp(-delta_log) - self.c0)
        hi = (yp + self.c0) * np.exp(delta_log) - self.c0
        return lo, hi


def _panel_regimes(df: pd.DataFrame) -> np.ndarray | None:
    if "timestamp_utc" not in df.columns:
        return None
    ts = pd.to_datetime(df["timestamp_utc"], utc=True)
    month = ts.dt.month
    rain = df["precipitation"].fillna(0.0) if "precipitation" in df.columns else pd.Series(0.0, index=df.index)
    pblh = df["pblh_filled"].fillna(500.0) if "pblh_filled" in df.columns else pd.Series(500.0, index=df.index)
    is_monsoon = month.isin([6, 7, 8, 9]) | (rain > 0.2)
    is_winter = (~is_monsoon) & (month.isin([11, 12, 1, 2]) | (pblh < 280.0))
    return np.where(is_monsoon, "monsoon", np.where(is_winter, "winter_inversion", "normal")).astype(str)


def validate_stage5_coverage_and_shap(
    panel: pd.DataFrame,
    surrogate: PerSectorSurrogate,
) -> dict[str, Any]:
    """Verify leak-free 85%-95% empirical coverage on held-out rolling folds and <50 ms SHAP."""
    df = panel.sort_values(["timestamp_utc", "station_id"]).reset_index(drop=True)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    regimes = _panel_regimes(df)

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

        cal_reg = regimes[cal_idx] if regimes is not None else None
        te_reg = regimes[te_mask] if regimes is not None else None
        cal_surr = ConformalIntervalCalibrator(target_alpha=0.10, min_scale=1.5).fit(
            ctm_y[cal_idx], cal_preds, regimes=cal_reg
        )
        lo_s, hi_s = cal_surr.predict_bounds(te_preds, regimes=te_reg)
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
