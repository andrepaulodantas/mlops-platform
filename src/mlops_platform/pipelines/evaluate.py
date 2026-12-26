"""Stage: evaluate the candidate model on the held-out test set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from mlops_platform.config import load_params, mapping
from mlops_platform.constants import MODEL_FEATURE_COLUMNS, TARGET_COLUMN
from mlops_platform.logging import configure_logging, get_logger
from mlops_platform.models.artifacts import load_local_model

logger = get_logger(__name__)


def compute_metrics(
    y_true: pd.Series,
    probabilities: pd.Series,
    threshold: float,
) -> dict[str, float]:
    predictions = (probabilities >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "positive_rate": float(predictions.mean()),
    }


def run(params: dict[str, Any]) -> dict[str, float]:
    paths = mapping(params, "paths")
    train_params = mapping(params, "train")
    candidate_dir = Path(str(paths["candidate_model_dir"]))
    model, metadata = load_local_model(candidate_dir)
    test_frame = pd.read_parquet(Path(str(paths["features_test"])))
    features = test_frame.loc[:, list(MODEL_FEATURE_COLUMNS)].astype(float)
    probabilities = pd.Series(model.predict_proba(features)[:, 1])
    metrics = compute_metrics(
        test_frame[TARGET_COLUMN].astype(int),
        probabilities,
        threshold=float(train_params["decision_threshold"]),
    )
    metadata.metrics = metrics
    metadata.n_test = len(test_frame)
    (candidate_dir / "metadata.json").write_text(
        json.dumps(metadata.to_dict(), indent=2),
        encoding="utf-8",
    )

    report_path = Path(str(paths["evaluation_report"]))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    mlflow_run = candidate_dir / "mlflow_run.json"
    if mlflow_run.exists():
        try:
            import mlflow

            payload = json.loads(mlflow_run.read_text(encoding="utf-8"))
            mlflow.set_tracking_uri(payload.get("tracking_uri", "mlruns"))
            with mlflow.start_run(run_id=payload["run_id"]):
                mlflow.log_metrics(metrics)
        except Exception as exc:
            logger.warning("Unable to log evaluation metrics to MLflow: %s", exc)

    logger.info("Evaluation metrics: %s", metrics)
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="params.yaml")
    args = parser.parse_args(argv)
    configure_logging()
    run(load_params(args.config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
