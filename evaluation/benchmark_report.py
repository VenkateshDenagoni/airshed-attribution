"""Week 6 Benchmark Report & Chang & Hanna Diagnostic Plots generator."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from evaluation.ablations import run_ablation_benchmarks
from evaluation.metrics import interval_coverage
from evaluation.splitters import rolling_origin_temporal_splits
from ml.config import ROOT_DIR, get_airshed_config
from ml.stage4_surrogate.pmf_surrogate import (
    SURROGATE_FEATURES,
    PerSectorSurrogate,
    _fit_surrogate_models,
)
from ml.stage5_explainability.uncertainty import (
    ConformalIntervalCalibrator,
    _panel_regimes,
    validate_stage5_coverage_and_shap,
)

logger = logging.getLogger(__name__)

PROCESSED_DIR = ROOT_DIR / "data" / "processed" / "hyderabad"
ARTIFACTS_DIR = ROOT_DIR / "artifacts" / "hyderabad"


def _compute_calibration_curve(
    levels: tuple[float, ...] = (0.50, 0.70, 0.80, 0.90, 0.95),
    city: str | None = None,
) -> dict[str, list[float]]:
    """Compute out-of-sample conformal calibration curve on the final seasonal test fold."""
    cfg = get_airshed_config(city)
    panel = pd.read_parquet(cfg.processed_dir / "stage4_surrogate_panel.parquet")
    panel["timestamp_utc"] = pd.to_datetime(panel["timestamp_utc"], utc=True)
    panel = panel.sort_values(["timestamp_utc", "station_id"]).reset_index(drop=True)
    regimes = _panel_regimes(panel)
    surr = PerSectorSurrogate.load(cfg.artifacts_dir / "stage4_surrogate.joblib")

    splits = list(rolling_origin_temporal_splits(panel["timestamp_utc"], n_splits=3, test_days=120, embargo_hours=48))
    tr_mask, te_mask, _ = splits[-1]
    tr_idx = np.where(tr_mask)[0]
    cut = int(len(tr_idx) * 0.80)
    fit_idx, cal_idx = tr_idx[:cut], tr_idx[cut:]

    fold_models = _fit_surrogate_models(panel.iloc[fit_idx], SURROGATE_FEATURES)
    fold_surr = PerSectorSurrogate(fold_models, SURROGATE_FEATURES, surr.group_scales, surr.camx_shares)
    cal_pred = fold_surr.predict_frame(panel.iloc[cal_idx])["total"].to_numpy()
    te_pred = fold_surr.predict_frame(panel.loc[te_mask])["total"].to_numpy()
    y_cal = panel.iloc[cal_idx]["target_total"].to_numpy()
    y_te = panel.loc[te_mask, "target_total"].to_numpy()
    cal_reg = regimes[cal_idx] if regimes is not None else None
    te_reg = regimes[te_mask] if regimes is not None else None

    nominal = []
    empirical = []
    for lvl in levels:
        cal = ConformalIntervalCalibrator(target_alpha=1.0 - lvl, min_scale=1.5).fit(
            y_cal, cal_pred, regimes=cal_reg
        )
        lo, hi = cal.predict_bounds(te_pred, regimes=te_reg)
        nominal.append(float(lvl))
        empirical.append(float(interval_coverage(y_te, lo, hi)))

    return {"nominal": nominal, "empirical": empirical}


def generate_diagnostic_plots(
    ablation_summary: dict[str, object],
    cal_curve: dict[str, list[float]],
    out_path: Path | None = None,
    city: str | None = None,
) -> Path:
    """Plot 2x2 Chang & Hanna suite: Ablation FAC2/RMSE, Parity FAC2, Taylor-like Stats, Calibration."""
    cfg = get_airshed_config(city)
    target_out = out_path or (cfg.artifacts_dir / "chang_hanna_diagnostics.png")
    ab_df = pd.read_parquet(cfg.processed_dir / "ablation_predictions.parquet")
    overall: dict[str, dict[str, float]] = ablation_summary["overall"]  # type: ignore[assignment]

    fig, axes = plt.subplots(2, 2, figsize=(13, 10), dpi=150)

    # 1. Ablation LOSO FAC2 & RMSE across models
    models = ["naive_osm", "prior_only", "full_5stage"]
    labels = ["Naive OSM-Only", "Prior-Only", "Full 5-Stage"]
    fac2_vals = [overall[m]["fac2"] for m in models]
    rmse_vals = [overall[m]["rmse"] for m in models]

    x = np.arange(len(models))
    w = 0.36
    ax1 = axes[0, 0]
    ax1_r = ax1.twinx()
    b1 = ax1.bar(x - w / 2, fac2_vals, width=w, color="#0284c7", label="LOSO FAC2")
    b2 = ax1_r.bar(x + w / 2, rmse_vals, width=w, color="#f97316", label="LOSO RMSE (µg/m³)")
    ax1.axhline(0.70, color="#0284c7", linestyle="--", linewidth=1, alpha=0.6)
    ax1.set_xticks(x, labels)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("FAC2 (fraction within 2x)")
    ax1_r.set_ylabel("RMSE (µg/m³)")
    ax1.set_title("LOSO Spatial CV Ablation (All Regimes)")
    ax1.legend([b1, b2], ["FAC2 (↑)", "RMSE (↓)"], loc="upper left", fontsize=8)

    # 2. FAC2 Scatter Parity Plot (Observed vs Full 5-Stage)
    ax2 = axes[0, 1]
    obs = ab_df["obs"].to_numpy()
    pred = ab_df["full_5stage"].to_numpy()
    ax2.scatter(obs, pred, s=12, alpha=0.45, color="#2563eb", edgecolors="none")
    lim = float(max(np.percentile(obs, 99), np.percentile(pred, 99), 80.0))
    line_x = np.linspace(0, lim, 100)
    ax2.plot(line_x, line_x, "k-", linewidth=1.2, label="1:1")
    ax2.plot(line_x, line_x * 2.0, "r--", linewidth=0.9, label="2:1 / 1:2 (FAC2)")
    ax2.plot(line_x, line_x * 0.5, "r--", linewidth=0.9)
    ax2.set_xlim(0, lim)
    ax2.set_ylim(0, lim)
    ax2.set_xlabel("Observed Cleaned PM2.5 (µg/m³)")
    ax2.set_ylabel("Full 5-Stage LOSO Prediction (µg/m³)")
    ax2.set_title(f"FAC2 Parity Plot (FAC2={overall['full_5stage']['fac2']:.3f}, |FB|={overall['full_5stage']['abs_fb']:.3f})")
    ax2.legend(loc="upper left", fontsize=8)

    # 3. Polar Taylor-style correlation vs normalized std diagram
    ax3 = fig.add_subplot(2, 2, 3, projection="polar")
    axes[1, 0].remove()
    obs_std = float(np.std(obs))
    colors = {"naive_osm": "#dc2626", "prior_only": "#d97706", "full_5stage": "#16a34a"}
    names = {"naive_osm": "Naive OSM-Only", "prior_only": "Prior-Only", "full_5stage": "Full 5-Stage"}
    ax3.scatter([0.0], [1.0], s=80, color="black", marker="*", label="Reference (Obs)")
    for m in models:
        r_val = max(0.0, min(1.0, overall[m]["r"]))
        theta = float(np.arccos(r_val))
        norm_sd = float(np.std(ab_df[m].to_numpy()) / max(obs_std, 1e-6))
        ax3.scatter([theta], [norm_sd], s=70, color=colors[m], label=f"{names[m]} (R={r_val:.2f})")
    ax3.set_thetamin(0)
    ax3.set_thetamax(90)
    ax3.set_title("Normalized Taylor Diagram (LOSO)", pad=14)
    ax3.legend(loc="upper right", bbox_to_anchor=(1.22, 1.05), fontsize=7.5)

    # 4. Stage 5 Conformal Calibration Curve
    ax4 = axes[1, 1]
    nom = cal_curve["nominal"]
    emp = cal_curve["empirical"]
    ax4.plot([0.45, 1.0], [0.45, 1.0], "k--", linewidth=1.1, label="Ideal Calibration")
    ax4.plot(nom, emp, "o-", color="#7c3aed", linewidth=2, label="Observed Conformal Coverage")
    ax4.fill_between([0.85, 0.95], 0.85, 0.95, color="#22c55e", alpha=0.15, label="90% Target Band (85–95%)")
    ax4.set_xlim(0.45, 0.98)
    ax4.set_ylim(0.45, 0.98)
    ax4.set_xlabel("Nominal Credible Level")
    ax4.set_ylabel("Empirical Held-Out Coverage")
    ax4.set_title("Stage 5 Uncertainty Calibration Curve")
    ax4.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    target_out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target_out, bbox_inches="tight")
    plt.close(fig)
    return target_out


def generate_benchmark_report(city: str | None = None) -> dict[str, object]:
    """Assemble full Stages 1-5 + Week 6 ablation report JSON and diagnostic plots."""
    cfg = get_airshed_config(city)
    proc_dir = cfg.processed_dir
    art_dir = cfg.artifacts_dir
    art_dir.mkdir(parents=True, exist_ok=True)

    stage1_ckpt = torch.load(art_dir / "stage1_dae.pt", map_location="cpu", weights_only=False)
    stage3_npz = np.load(art_dir / "stage3_params.npz")
    stage4_metrics = json.loads((art_dir / "stage4_metrics.json").read_text(encoding="utf-8"))

    stage5_path = art_dir / "stage5_metrics.json"
    if stage5_path.exists():
        stage5_metrics = json.loads(stage5_path.read_text(encoding="utf-8"))
    else:
        panel = pd.read_parquet(proc_dir / "stage4_surrogate_panel.parquet")
        surr = PerSectorSurrogate.load(art_dir / "stage4_surrogate.joblib")
        stage5_metrics = validate_stage5_coverage_and_shap(panel, surr)
        stage5_path.write_text(json.dumps(stage5_metrics, indent=2), encoding="utf-8")

    ablation_summary = run_ablation_benchmarks(city=cfg.city_name)
    cal_curve = _compute_calibration_curve(city=cfg.city_name)
    plot_path = generate_diagnostic_plots(ablation_summary, cal_curve, city=cfg.city_name)

    report = {
        "city": cfg.city_name,
        "stage1_denoiser": stage1_ckpt["metrics"],
        "stage3_physics_bayes": {
            "kernel_calibration": float(stage3_npz["kernel_calibration"]),
        },
        "stage4_surrogate": stage4_metrics,
        "stage5_explainability": stage5_metrics,
        "calibration_curve": cal_curve,
        "ablations": ablation_summary,
        "diagnostics_plot": str(plot_path),
    }
    report_path = art_dir / "benchmark_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved full benchmark report -> %s and plot -> %s", report_path, plot_path)
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--city", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    out = generate_benchmark_report(city=args.city)
    print("Ablation gain (pp FAC2):", out["ablations"]["full_vs_naive_osm_fac2_gain_pp"])
    print("Ablation RMSE drop (%):", out["ablations"]["full_vs_naive_osm_rmse_drop_pct"])
