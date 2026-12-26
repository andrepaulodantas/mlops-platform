"""Stage: quality gate that promotes a candidate model into production."""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from mlops_platform.config import load_params, mapping
from mlops_platform.logging import configure_logging, get_logger
from mlops_platform.models.artifacts import load_local_model

logger = get_logger(__name__)


@dataclass(frozen=True)
class PromotionDecision:
    """Result of the ROC-AUC and F1 promotion gate."""

    promoted: bool
    roc_auc: float
    f1: float
    min_roc_auc: float
    min_f1: float
    reasons: list[str]
    model_version: str


def evaluate_gate(
    metrics: dict[str, float],
    min_roc_auc: float,
    min_f1: float,
    model_version: str,
) -> PromotionDecision:
    reasons: list[str] = []
    roc_auc = float(metrics["roc_auc"])
    f1 = float(metrics["f1"])
    if roc_auc < min_roc_auc:
        reasons.append(f"roc_auc {roc_auc:.4f} < {min_roc_auc:.4f}")
    if f1 < min_f1:
        reasons.append(f"f1 {f1:.4f} < {min_f1:.4f}")
    return PromotionDecision(
        promoted=not reasons,
        roc_auc=roc_auc,
        f1=f1,
        min_roc_auc=min_roc_auc,
        min_f1=min_f1,
        reasons=reasons,
        model_version=model_version,
    )


def _register_mlflow(candidate_dir: Path, model_name: str) -> None:
    run_file = candidate_dir / "mlflow_run.json"
    if not run_file.exists():
        return
    try:
        import mlflow
        from mlflow.tracking import MlflowClient

        payload = json.loads(run_file.read_text(encoding="utf-8"))
        mlflow.set_tracking_uri(payload.get("tracking_uri", "mlruns"))
        model_uri = f"runs:/{payload['run_id']}/model"
        registered = mlflow.register_model(model_uri, model_name)
        client = MlflowClient()
        client.transition_model_version_stage(
            name=model_name,
            version=registered.version,
            stage="Production",
            archive_existing_versions=True,
        )
        logger.info("Registered MLflow model %s version %s", model_name, registered.version)
    except Exception as exc:
        logger.warning("MLflow registry promotion skipped: %s", exc)


def run(params: dict[str, Any]) -> PromotionDecision:
    paths = mapping(params, "paths")
    gate = mapping(params, "promotion")
    mlflow_params = mapping(params, "mlflow") if "mlflow" in params else {}
    candidate_dir = Path(str(paths["candidate_model_dir"]))
    production_dir = Path(str(paths["production_model_dir"]))
    _, metadata = load_local_model(candidate_dir)
    decision = evaluate_gate(
        metadata.metrics,
        min_roc_auc=float(gate["min_roc_auc"]),
        min_f1=float(gate["min_f1"]),
        model_version=metadata.model_version,
    )

    decision_path = Path(str(paths["promotion_decision"]))
    decision_path.parent.mkdir(parents=True, exist_ok=True)
    decision_path.write_text(json.dumps(asdict(decision), indent=2), encoding="utf-8")

    if decision.promoted:
        if production_dir.exists():
            shutil.rmtree(production_dir)
        shutil.copytree(candidate_dir, production_dir)
        if bool(mlflow_params.get("enabled", True)) and bool(mlflow_params.get("register", True)):
            model_name = str(mlflow_params.get("model_name", "fraud-risk-scorer"))
            _register_mlflow(candidate_dir, model_name)
        logger.info("Promoted model version %s to %s", metadata.model_version, production_dir)
    else:
        logger.warning("Promotion rejected: %s", decision.reasons)
    return decision


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="params.yaml")
    args = parser.parse_args(argv)
    configure_logging()
    decision = run(load_params(args.config))
    return 0 if decision.promoted else 2


if __name__ == "__main__":
    raise SystemExit(main())
