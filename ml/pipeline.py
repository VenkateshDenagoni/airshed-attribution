"""One-command end-to-end 5-stage pipeline runner for any configured Indian city."""

from __future__ import annotations

import argparse
import json
import logging
from typing import Any

from evaluation.benchmark_report import generate_benchmark_report
from ml.config import get_airshed_config
from ml.ingestion.download_datasets import run_all as download_city_datasets
from ml.ingestion.load_priors import build_all_priors
from ml.stage1_denoiser.train_dae import train_and_evaluate_stage1
from ml.stage2_background.cwt_xgboost import train_and_evaluate_stage2
from ml.stage3_physics_bayes.map_assimilator import run_stage3_validation
from ml.stage4_surrogate.pmf_surrogate import train_and_evaluate_stage4

logger = logging.getLogger(__name__)


def run_city_pipeline(
    city: str | None = None,
    year: int = 2026,
    epochs: int = 12,
    skip_download: bool = False,
) -> dict[str, Any]:
    """Run ingestion -> priors -> Stages 1..4 -> Stage 5 & Week 6 benchmarks for ``city``."""
    cfg = get_airshed_config(city)
    logger.info("=== Starting 5-Stage Pipeline for %s (year=%d) ===", cfg.city_name, year)

    if not skip_download:
        download_city_datasets(city=cfg.city_name, include_cpcb_history=True)

    priors = build_all_priors(year=year, city=cfg.city_name)
    s1 = train_and_evaluate_stage1(city=cfg.city_name, epochs=epochs)
    s2 = train_and_evaluate_stage2(city=cfg.city_name)
    s3 = run_stage3_validation(city=cfg.city_name)
    s4 = train_and_evaluate_stage4(city=cfg.city_name)
    report = generate_benchmark_report(city=cfg.city_name)

    return {
        "city": cfg.city_name,
        "year": year,
        "priors": {k: str(v) for k, v in priors.items()},
        "stage1": {"dae_rmse": s1["dae_rmse"], "rmse_reduction": s1["rmse_reduction"], "spike_f1": s1["spike_f1"]},
        "stage2_regional_cv": s2["regional_cv_mean"],
        "stage3": s3,
        "stage4_cv": s4["total_cv_mean"],
        "ablations": report["ablations"]["overall"],  # type: ignore[index]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 5-stage attribution engine for a city.")
    parser.add_argument("--city", default="Hyderabad", help="Configured Indian city name")
    parser.add_argument("--year", type=int, default=2026, help="Emission prior target year")
    parser.add_argument("--epochs", type=int, default=12, help="Stage 1 DAE training epochs")
    parser.add_argument("--skip-download", action="store_true", help="Reuse existing raw files")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    summary = run_city_pipeline(
        city=args.city,
        year=args.year,
        epochs=args.epochs,
        skip_download=args.skip_download,
    )
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
