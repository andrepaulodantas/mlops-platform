"""Stage: train a gradient boosting fraud classifier and log to MLflow."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from mlops_platform.config import load_params, mapping
from mlops_platform.constants import MODEL_FEATURE_COLUMNS, TARGET_COLUMN
from mlops_platform.logging import configure_logging, get_logger
from mlops_platform.models.artifacts import default_metadata, save_local_model

logger = get_logger(__name__)


def _maybe_mlflow_start(params: dict[str, Any]) -> Any:
    tracking = dict(params.get("mlflow", {}))
    if not tracking.get("enabled", True):
        return None
    try:
        import mlflow
    except ImportError:
        logger.warning("MLflow is not installed; training will only export local artifacts")
        return None
    tracking_uri = str(tracking.get("tracking_uri", "sqlite:///mlruns/mlflow.db"))
    if tracking_uri.startswith("sqlite:///"):
        db_path = Path(tracking_uri.removeprefix("sqlite:///"))
        db_path.parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(str(tracking.get("experiment_name", "fraud-risk-scorer")))
    return mlflow


def run(params: dict[str, Any]) -> Path:
    paths = mapping(params, "paths")
    train_params = mapping(params, "train")
    data_params = mapping(params, "data")

    train_frame = pd.read_parquet(Path(str(paths["features_train"])))
    features = train_frame.loc[:, list(MODEL_FEATURE_COLUMNS)].astype(float)
    target = train_frame[TARGET_COLUMN].astype(int)

    model = HistGradientBoostingClassifier(
        max_depth=int(train_params["max_depth"]),
        learning_rate=float(train_params["learning_rate"]),
        max_iter=int(train_params["max_iter"]),
        min_samples_leaf=int(train_params["min_samples_leaf"]),
        l2_regularization=float(train_params["l2_regularization"]),
        class_weight="balanced",
        random_state=int(data_params["seed"]),
    )
    model.fit(features, target)

    candidate_dir = Path(str(paths["candidate_model_dir"]))
    metadata = default_metadata(
        model_version=str(train_params["model_version"]),
        algorithm="HistGradientBoostingClassifier",
        n_train=len(train_frame),
        n_test=0,
        metrics={},
        threshold=float(train_params["decision_threshold"]),
    )
    reference = train_frame.loc[:, list(MODEL_FEATURE_COLUMNS)].astype(float)
    save_local_model(model, metadata, candidate_dir, reference)

    mlflow = None
    try:
        mlflow = _maybe_mlflow_start(params)
    except Exception as exc:
        logger.warning("MLflow tracking unavailable; continuing with local artifacts: %s", exc)
        mlflow = None
    if mlflow is not None:
        try:
            with mlflow.start_run(run_name=f"train-{metadata.model_version}"):
                mlflow.log_params(
                    {
                        "max_depth": train_params["max_depth"],
                        "learning_rate": train_params["learning_rate"],
                        "max_iter": train_params["max_iter"],
                        "min_samples_leaf": train_params["min_samples_leaf"],
                        "l2_regularization": train_params["l2_regularization"],
                        "n_train": len(train_frame),
                        "seed": data_params["seed"],
                    }
                )
                mlflow.sklearn.log_model(
                    model,
                    name="model",
                    serialization_format="cloudpickle",
                )
                mlflow.log_artifact(str(candidate_dir / "metadata.json"))
                run_id = mlflow.active_run().info.run_id if mlflow.active_run() else ""
                (candidate_dir / "mlflow_run.json").write_text(
                    json.dumps(
                        {"run_id": run_id, "tracking_uri": mlflow.get_tracking_uri()},
                        indent=2,
                    ),
                    encoding="utf-8",
                )
        except Exception as exc:
            logger.warning("MLflow run logging failed; local artifacts remain available: %s", exc)

    logger.info("Trained candidate model at %s", candidate_dir)
    return candidate_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="params.yaml")
    args = parser.parse_args(argv)
    configure_logging()
    run(load_params(args.config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
