"""Unit tests for Stage 4 surrogate/scenario engine and Stage 5 SHAP/uncertainty."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from ml.stage4_surrogate.pmf_surrogate import (
    POLICY_GROUPS,
    PerSectorSurrogate,
    load_camx_baseline_shares,
)
from ml.stage4_surrogate.scenario_engine import (
    compute_cpcb_pm25_aqi,
    simulate_policy_scenario,
)
from ml.stage5_explainability.shap_explainer import Stage5ShapExplainer
from ml.stage5_explainability.uncertainty import (
    ConformalIntervalCalibrator,
    compute_sankey_error_bands,
)


def test_camx_baseline_shares_sum_to_one() -> None:
    shares = load_camx_baseline_shares("Hyderabad")
    assert set(shares.keys()) == set(POLICY_GROUPS)
    assert np.isclose(sum(shares.values()), 1.0, atol=1e-6)
    assert shares["regional"] > 0.20


def test_cpcb_aqi_breakpoints_and_policy_scenario() -> None:
    aqi_30, cat_30 = compute_cpcb_pm25_aqi(30.0)
    assert aqi_30 == 50 and cat_30 == "Good"
    aqi_90, cat_90 = compute_cpcb_pm25_aqi(90.0)
    assert aqi_90 == 200 and cat_90 == "Moderate"

    baseline = {g: 10.0 for g in POLICY_GROUPS}  # total = 80.0 ug/m3
    res = simulate_policy_scenario(baseline, {"transport": 0.5, "waste": 0.0})
    assert np.isclose(res.baseline_pm25, 80.0)
    assert np.isclose(res.simulated_pm25, 65.0)
    assert res.delta_pm25 < 0.0
    assert res.simulated_aqi < res.baseline_aqi


def test_stage5_shap_and_error_bands_on_synthetic_surrogate() -> None:
    rng = np.random.default_rng(1)
    feat_cols = ["pblh_filled", "wind_speed_10m", "c_regional_pred"]
    X = pd.DataFrame(
        {
            "pblh_filled": rng.uniform(150.0, 1200.0, size=120),
            "wind_speed_10m": rng.uniform(0.5, 5.0, size=120),
            "c_regional_pred": rng.uniform(10.0, 35.0, size=120),
        }
    )
    models = {}
    for idx, grp in enumerate(POLICY_GROUPS):
        y = 2.0 + 0.3 * X["c_regional_pred"] - 0.002 * X["pblh_filled"] + idx * 0.5
        m = lgb.LGBMRegressor(n_estimators=15, learning_rate=0.1, random_state=42, verbose=-1)
        m.fit(X, y)
        models[grp] = m

    surr = PerSectorSurrogate(models, feat_cols, {g: 1.0 for g in POLICY_GROUPS}, {g: 0.125 for g in POLICY_GROUPS})
    preds, pred_ms = surr.predict_single(X.iloc[0])
    assert set(preds.keys()) == set(POLICY_GROUPS)
    assert pred_ms >= 0.0

    explainer = Stage5ShapExplainer(surr)
    drivers, shap_ms = explainer.explain_point(X.iloc[0], top_k=3)
    assert len(drivers["transport"]) == 3
    assert "explanation" in drivers["transport"][0]
    assert shap_ms >= 0.0

    cov_alpha = np.eye(13) * 0.04
    d12 = np.ones(12) * 1.5
    bands = compute_sankey_error_bands(preds, cov_alpha=cov_alpha, sector_d_12=d12, c_regional_prior=20.0)
    for grp in POLICY_GROUPS:
        assert bands[grp]["ci_low_ug"] <= bands[grp]["mean_ug"] <= bands[grp]["ci_high_ug"]
        assert bands[grp]["plus_minus_pct"] > 0.0


def test_conformal_calibrator_hits_target_coverage() -> None:
    rng = np.random.default_rng(10)
    y_cal_pred = rng.uniform(10.0, 50.0, size=400)
    y_cal_true = y_cal_pred + rng.normal(0.0, 4.0, size=400)
    cal = ConformalIntervalCalibrator(target_alpha=0.10).fit(y_cal_true, y_cal_pred)

    y_te_pred = rng.uniform(10.0, 50.0, size=400)
    y_te_true = y_te_pred + rng.normal(0.0, 4.0, size=400)
    lo, hi = cal.predict_bounds(y_te_pred)
    cov = float(np.mean((y_te_true >= lo) & (y_te_true <= hi)))
    assert 0.85 <= cov <= 0.95
    assert np.all(lo >= 0.0)

    # Regime-conditioned log-conformal calibration across winter inversion vs monsoon
    reg_cal = np.array(["monsoon"] * 200 + ["winter_inversion"] * 200)
    y_reg_true = np.maximum(
        y_cal_pred + rng.normal(0.0, np.where(reg_cal == "winter_inversion", 8.0, 2.0)),
        0.5,
    )
    cal_r = ConformalIntervalCalibrator(target_alpha=0.10).fit(y_reg_true, y_cal_pred, regimes=reg_cal)
    reg_te = np.array(["monsoon"] * 200 + ["winter_inversion"] * 200)
    y_te_r = np.maximum(
        y_te_pred + rng.normal(0.0, np.where(reg_te == "winter_inversion", 8.0, 2.0)),
        0.5,
    )
    lo_r, hi_r = cal_r.predict_bounds(y_te_pred, regimes=reg_te)
    cov_r = float(np.mean((y_te_r >= lo_r) & (y_te_r <= hi_r)))
    assert 0.85 <= cov_r <= 0.95
    assert np.mean(hi_r[200:] - lo_r[200:]) > np.mean(hi_r[:200] - lo_r[:200])
