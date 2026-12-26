"""API error and shadow-routing coverage."""

from pathlib import Path

from fastapi.testclient import TestClient

from mlops_platform.config import get_settings
from tests.conftest import SAMPLE_TRANSACTION, train_small_model


def test_ready_returns_503_without_model(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("MLOPS_LOCAL_MODEL_DIR", str(tmp_path / "missing"))
    monkeypatch.setenv("MLOPS_MODEL_URI", "")
    get_settings.cache_clear()
    from mlops_platform.api.app import create_app

    with TestClient(create_app()) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert client.get("/v1/model/info").status_code == 503
        response = client.post("/v1/predict", json=SAMPLE_TRANSACTION)
        assert response.status_code == 503
    get_settings.cache_clear()


def test_shadow_header_returns_shadow_score(
    trained_model_dir: Path,
    tmp_path: Path,
    monkeypatch,  # type: ignore[no-untyped-def]
) -> None:
    canary_dir = tmp_path / "canary"
    train_small_model(canary_dir, seed=21)
    monkeypatch.setenv("MLOPS_LOCAL_MODEL_DIR", str(trained_model_dir))
    monkeypatch.setenv("MLOPS_CANARY_MODEL_DIR", str(canary_dir))
    monkeypatch.setenv("MLOPS_SHADOW_MODEL_DIR", str(canary_dir))
    monkeypatch.setenv("MLOPS_SHADOW_ENABLED", "true")
    monkeypatch.setenv("MLOPS_MODEL_URI", "")
    get_settings.cache_clear()
    from mlops_platform.api.app import create_app

    with TestClient(create_app()) as client:
        response = client.post(
            "/v1/predict",
            json=SAMPLE_TRANSACTION,
            headers={"X-Model-Channel": "shadow"},
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["shadow"] is not None
        assert payload["model_channel"] == "production"
    get_settings.cache_clear()
