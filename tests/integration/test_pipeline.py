"""Smoke tests for the training, evaluation, and promotion pipeline."""

from pathlib import Path

import yaml

from mlops_platform.pipelines.run import run_pipeline


def _write_params(tmp_path: Path) -> Path:
    payload = {
        "data": {
            "seed": 42,
            "n_train": 700,
            "n_test": 200,
            "n_production": 200,
            "fraud_rate_target": 0.14,
            "production_drift": False,
        },
        "train": {
            "model_version": "smoke-1.0.0",
            "max_depth": 4,
            "learning_rate": 0.1,
            "max_iter": 60,
            "min_samples_leaf": 10,
            "l2_regularization": 0.0,
            "decision_threshold": 0.5,
        },
        "promotion": {"min_roc_auc": 0.80, "min_f1": 0.55},
        "drift": {"psi_threshold": 0.20, "ks_pvalue_threshold": 0.05, "n_bins": 10},
        "mlflow": {
            "enabled": True,
            "register": False,
            "tracking_uri": f"sqlite:///{tmp_path / 'mlruns' / 'mlflow.db'}",
            "experiment_name": "smoke",
            "model_name": "fraud-risk-scorer",
        },
        "paths": {
            "raw_train": str(tmp_path / "data/raw/train.csv"),
            "raw_test": str(tmp_path / "data/raw/test.csv"),
            "production_batch": str(tmp_path / "data/raw/production.csv"),
            "schema_report": str(tmp_path / "artifacts/reports/schema_report.json"),
            "features_train": str(tmp_path / "data/features/train.parquet"),
            "features_test": str(tmp_path / "data/features/test.parquet"),
            "features_production": str(tmp_path / "data/features/production.parquet"),
            "candidate_model_dir": str(tmp_path / "artifacts/models/candidate"),
            "production_model_dir": str(tmp_path / "artifacts/models/production"),
            "evaluation_report": str(tmp_path / "artifacts/reports/evaluation.json"),
            "promotion_decision": str(tmp_path / "artifacts/reports/promotion_decision.json"),
            "drift_report": str(tmp_path / "artifacts/reports/drift_report.json"),
            "reference_features": str(
                tmp_path / "artifacts/models/production/reference_features.parquet"
            ),
        },
    }
    config_path = tmp_path / "params.yaml"
    config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return config_path


def test_pipeline_trains_evaluates_and_promotes(tmp_path: Path) -> None:
    config_path = _write_params(tmp_path)
    exit_code = run_pipeline(str(config_path))
    assert exit_code == 0
    production = tmp_path / "artifacts/models/production"
    assert (production / "model.joblib").exists()
    assert (production / "metadata.json").exists()
    assert (tmp_path / "artifacts/reports/evaluation.json").exists()
    assert (tmp_path / "artifacts/reports/promotion_decision.json").exists()
    assert (tmp_path / "artifacts/reports/drift_report.json").exists()
