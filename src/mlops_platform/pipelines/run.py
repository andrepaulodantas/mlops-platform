"""End-to-end training pipeline orchestrator."""

from __future__ import annotations

import argparse
from pathlib import Path

from mlops_platform.config import load_params
from mlops_platform.logging import configure_logging, get_logger
from mlops_platform.monitoring.drift import run_drift_job
from mlops_platform.pipelines import evaluate, features, generate_data, promote, train, validate

logger = get_logger(__name__)


def run_pipeline(config_path: str = "params.yaml") -> int:
    params = load_params(config_path)
    generate_data.run(params)
    validate.run(params)
    features.run(params)
    train.run(params)
    evaluate.run(params)
    decision = promote.run(params)
    paths = params["paths"]
    drift_params = params["drift"]
    production_model = Path(str(paths["production_model_dir"]))
    reference = production_model / "reference_features.parquet"
    if not reference.exists():
        reference = Path(str(paths["candidate_model_dir"])) / "reference_features.parquet"
    run_drift_job(
        reference_path=reference,
        production_path=Path(str(paths["features_production"])),
        output_path=Path(str(paths["drift_report"])),
        psi_threshold=float(drift_params["psi_threshold"]),
        ks_pvalue_threshold=float(drift_params["ks_pvalue_threshold"]),
    )
    logger.info("Pipeline finished promoted=%s", decision.promoted)
    return 0 if decision.promoted else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the fraud-risk training pipeline")
    parser.add_argument("--config", default="params.yaml")
    args = parser.parse_args(argv)
    configure_logging()
    return run_pipeline(args.config)


if __name__ == "__main__":
    raise SystemExit(main())
