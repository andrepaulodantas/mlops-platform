"""Model registry loader with MLflow URI support and local artifact fallback."""

from __future__ import annotations

import socket
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
from sklearn.base import ClassifierMixin

from mlops_platform.config import Settings
from mlops_platform.logging import get_logger
from mlops_platform.models.artifacts import ModelMetadata, load_local_model

logger = get_logger(__name__)


@dataclass
class LoadedModel:
    """A serving-ready model plus provenance."""

    model: ClassifierMixin
    metadata: ModelMetadata
    channel: str
    source: str


def _tracking_reachable(tracking_uri: str) -> bool:
    if not tracking_uri or tracking_uri.startswith("file:") or tracking_uri == "mlruns":
        return True
    parsed = urlparse(tracking_uri)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return True
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((parsed.hostname, port), timeout=1.0):
            return True
    except OSError:
        logger.warning("MLflow tracking server %s is unreachable", tracking_uri)
        return False


def _try_load_mlflow(model_uri: str, tracking_uri: str) -> LoadedModel | None:
    if not model_uri:
        return None
    if tracking_uri and not _tracking_reachable(tracking_uri):
        return None
    try:
        import os

        import mlflow
        from mlflow.sklearn import load_model
    except ImportError:
        logger.warning("MLflow is not available; skipping registry load")
        return None

    try:
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "3")
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        model = load_model(model_uri)  # type: ignore[no-untyped-call]
        version = model_uri.rsplit("/", maxsplit=1)[-1]
        metadata = ModelMetadata(
            model_name="fraud-risk-scorer",
            model_version=str(version),
            algorithm=type(model).__name__,
            feature_columns=[],
            trained_at="",
            n_train=0,
            n_test=0,
            metrics={},
            threshold=0.5,
            source="mlflow",
        )
        # Prefer local metadata when the URI resolved but a sidecar exists.
        return LoadedModel(model=model, metadata=metadata, channel="production", source="mlflow")
    except Exception as exc:
        logger.warning("MLflow model load failed for %s: %s", model_uri, exc)
        return None


def load_channel_model(
    channel: str,
    settings: Settings,
) -> LoadedModel:
    """Load the model for a serving channel, falling back to local artifacts."""
    if channel == "production" and settings.model_uri:
        loaded = _try_load_mlflow(settings.model_uri, settings.mlflow_tracking_uri)
        if loaded is not None:
            sidecar = settings.local_model_dir / "metadata.json"
            if sidecar.exists():
                _, metadata = load_local_model(settings.local_model_dir)
                loaded.metadata = metadata
                loaded.metadata.source = "mlflow"
            loaded.channel = channel
            return loaded

    directory = settings.local_model_dir if channel == "production" else settings.canary_model_dir
    if channel == "shadow":
        directory = settings.shadow_model_dir
    model, metadata = load_local_model(Path(directory))
    metadata.source = "local"
    return LoadedModel(model=model, metadata=metadata, channel=channel, source="local")


def load_reference_features(path: Path) -> pd.DataFrame | None:
    """Load reference features used for drift comparison."""
    if not path.exists():
        logger.warning("Reference features not found at %s", path)
        return None
    return pd.read_parquet(path)


class ModelRegistry:
    """In-process cache of production, canary, and shadow models."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._models: dict[str, LoadedModel] = {}
        self.reference_features: pd.DataFrame | None = None

    def load(self) -> None:
        """Load production model and optional canary/shadow artifacts."""
        self._models["production"] = load_channel_model("production", self.settings)
        for channel, directory in (
            ("canary", self.settings.canary_model_dir),
            ("shadow", self.settings.shadow_model_dir),
        ):
            if Path(directory).joinpath("model.joblib").exists():
                try:
                    self._models[channel] = load_channel_model(channel, self.settings)
                except Exception as exc:
                    logger.warning("Optional %s model failed to load: %s", channel, exc)
        reference_path = self.settings.reference_features_path
        if not reference_path.exists():
            candidate = self.settings.local_model_dir / "reference_features.parquet"
            reference_path = candidate
        self.reference_features = load_reference_features(reference_path)
        logger.info(
            "Loaded production model version %s from %s",
            self._models["production"].metadata.model_version,
            self._models["production"].source,
        )

    @property
    def ready(self) -> bool:
        return "production" in self._models

    def get(self, channel: str) -> LoadedModel:
        if channel in self._models:
            return self._models[channel]
        if channel != "production" and "production" in self._models:
            logger.warning("Channel %s unavailable; using production model", channel)
            return self._models["production"]
        raise RuntimeError(f"Model channel '{channel}' is not loaded")

    def available_channels(self) -> list[str]:
        return sorted(self._models)
