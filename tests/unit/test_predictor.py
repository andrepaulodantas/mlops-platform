"""Tests for scoring helpers."""

from pathlib import Path

from mlops_platform.data.generate import generate_transactions
from mlops_platform.models.artifacts import load_local_model
from mlops_platform.models.predictor import risk_label, score_loaded_model
from mlops_platform.models.registry import LoadedModel


def test_risk_label_bands() -> None:
    assert risk_label(0.1) == "low"
    assert risk_label(0.4) == "medium"
    assert risk_label(0.9) == "high"


def test_score_loaded_model_returns_probabilities(trained_model_dir: Path) -> None:
    model, metadata = load_local_model(trained_model_dir)
    loaded = LoadedModel(model=model, metadata=metadata, channel="production", source="local")
    frame = generate_transactions(50, seed=99).drop(columns=["is_fraud"])
    results = score_loaded_model(loaded, frame)
    assert len(results) == 50
    assert all(0.0 <= item.fraud_probability <= 1.0 for item in results)
