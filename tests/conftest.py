"""Shared pytest fixtures for unit and integration tests."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import HistGradientBoostingClassifier

from mlops_platform.config import get_settings
from mlops_platform.constants import MODEL_FEATURE_COLUMNS
from mlops_platform.data.features import engineer_features
from mlops_platform.data.generate import generate_transactions
from mlops_platform.models.artifacts import default_metadata, save_local_model
from mlops_platform.pipelines.evaluate import compute_metrics

SAMPLE_TRANSACTION = {
    "transaction_id": "txn-test-0001",
    "amount": 240.50,
    "hour_of_day": 23,
    "merchant_category": 9,
    "distance_from_home_km": 42.0,
    "txn_count_24h": 8,
    "avg_amount_7d": 55.0,
    "is_international": 1,
    "card_present": 0,
    "account_age_days": 21,
    "velocity_1h": 4,
}


def train_small_model(destination: Path, seed: int = 7) -> Path:
    frame = generate_transactions(800, seed=seed, fraud_rate_target=0.15)
    engineered = engineer_features(frame)
    model = HistGradientBoostingClassifier(
        max_depth=4,
        learning_rate=0.1,
        max_iter=80,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=seed,
    )
    features = engineered.loc[:, list(MODEL_FEATURE_COLUMNS)].astype(float)
    target = engineered["is_fraud"].astype(int)
    model.fit(features, target)
    probabilities = pd.Series(model.predict_proba(features)[:, 1])
    metrics = compute_metrics(target, probabilities, threshold=0.5)
    metadata = default_metadata(
        model_version="test-1.0.0",
        algorithm="HistGradientBoostingClassifier",
        n_train=len(frame),
        n_test=len(frame),
        metrics=metrics,
        threshold=0.5,
    )
    save_local_model(model, metadata, destination, features)
    return destination


@pytest.fixture(scope="session")
def trained_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    destination = tmp_path_factory.mktemp("model") / "production"
    return train_small_model(destination)


@pytest.fixture
def api_client(
    trained_model_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[TestClient]:
    monkeypatch.setenv("MLOPS_LOCAL_MODEL_DIR", str(trained_model_dir))
    monkeypatch.setenv("MLOPS_CANARY_MODEL_DIR", str(trained_model_dir.parent / "missing-canary"))
    monkeypatch.setenv("MLOPS_SHADOW_MODEL_DIR", str(trained_model_dir.parent / "missing-shadow"))
    monkeypatch.setenv(
        "MLOPS_REFERENCE_FEATURES_PATH",
        str(trained_model_dir / "reference_features.parquet"),
    )
    monkeypatch.setenv("MLOPS_MODEL_URI", "")
    monkeypatch.setenv("MLOPS_CANARY_TRAFFIC_PERCENT", "0")
    monkeypatch.setenv("MLOPS_SHADOW_ENABLED", "false")
    get_settings.cache_clear()

    from mlops_platform.api.app import create_app

    with TestClient(create_app()) as client:
        yield client
    get_settings.cache_clear()
