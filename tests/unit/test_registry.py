"""Tests for local model registry fallback."""

from pathlib import Path

from mlops_platform.config import Settings
from mlops_platform.models.registry import ModelRegistry, load_channel_model


def test_local_fallback_loads_without_mlflow(trained_model_dir: Path) -> None:
    settings = Settings(
        model_uri="models:/fraud-risk-scorer/Production",
        mlflow_tracking_uri="http://127.0.0.1:9",
        local_model_dir=trained_model_dir,
        canary_model_dir=trained_model_dir.parent / "missing",
        shadow_model_dir=trained_model_dir.parent / "missing",
        reference_features_path=trained_model_dir / "reference_features.parquet",
    )
    loaded = load_channel_model("production", settings)
    assert loaded.source == "local"
    registry = ModelRegistry(settings)
    registry.load()
    assert registry.ready
    assert registry.get("canary").metadata.model_version == loaded.metadata.model_version
