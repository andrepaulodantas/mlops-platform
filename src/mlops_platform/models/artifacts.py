"""Local model artifact layout and metadata helpers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.base import ClassifierMixin

from mlops_platform.constants import MODEL_FEATURE_COLUMNS, MODEL_NAME


@dataclass
class ModelMetadata:
    """Serialized metadata stored next to a trained model."""

    model_name: str
    model_version: str
    algorithm: str
    feature_columns: list[str]
    trained_at: str
    n_train: int
    n_test: int
    metrics: dict[str, float]
    threshold: float
    source: str = "local"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ModelMetadata:
        return cls(
            model_name=str(payload["model_name"]),
            model_version=str(payload["model_version"]),
            algorithm=str(payload["algorithm"]),
            feature_columns=list(payload["feature_columns"]),
            trained_at=str(payload["trained_at"]),
            n_train=int(payload["n_train"]),
            n_test=int(payload["n_test"]),
            metrics={key: float(value) for key, value in dict(payload["metrics"]).items()},
            threshold=float(payload.get("threshold", 0.5)),
            source=str(payload.get("source", "local")),
        )


def utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def save_local_model(
    model: ClassifierMixin,
    metadata: ModelMetadata,
    destination: Path,
    reference_features: pd.DataFrame,
) -> Path:
    """Write model, metadata, and reference features to a local directory."""
    destination.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, destination / "model.joblib")
    (destination / "metadata.json").write_text(
        json.dumps(metadata.to_dict(), indent=2),
        encoding="utf-8",
    )
    reference_features.to_parquet(destination / "reference_features.parquet", index=False)
    return destination


def load_local_model(directory: Path) -> tuple[ClassifierMixin, ModelMetadata]:
    """Load a model and metadata from a local artifact directory."""
    model_path = directory / "model.joblib"
    metadata_path = directory / "metadata.json"
    if not model_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(f"Local model artifacts not found in {directory}")
    model = joblib.load(model_path)
    metadata = ModelMetadata.from_dict(json.loads(metadata_path.read_text(encoding="utf-8")))
    if metadata.feature_columns != list(MODEL_FEATURE_COLUMNS):
        raise ValueError("Loaded model feature columns do not match the serving contract")
    return model, metadata


def default_metadata(
    model_version: str,
    algorithm: str,
    n_train: int,
    n_test: int,
    metrics: dict[str, float],
    threshold: float,
) -> ModelMetadata:
    return ModelMetadata(
        model_name=MODEL_NAME,
        model_version=model_version,
        algorithm=algorithm,
        feature_columns=list(MODEL_FEATURE_COLUMNS),
        trained_at=utc_now_iso(),
        n_train=n_train,
        n_test=n_test,
        metrics=metrics,
        threshold=threshold,
    )
