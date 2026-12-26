"""Integration tests for the FastAPI inference service."""

from fastapi.testclient import TestClient

from tests.conftest import SAMPLE_TRANSACTION


def test_health_and_ready(api_client: TestClient) -> None:
    health = api_client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    ready = api_client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["model_loaded"] is True


def test_model_info(api_client: TestClient) -> None:
    response = api_client.get("/v1/model/info")
    assert response.status_code == 200
    payload = response.json()
    assert payload["model_version"] == "test-1.0.0"
    assert payload["source"] == "local"
    assert "amount" in payload["feature_columns"]


def test_predict_single(api_client: TestClient) -> None:
    response = api_client.post("/v1/predict", json=SAMPLE_TRANSACTION)
    assert response.status_code == 200
    payload = response.json()
    assert payload["transaction_id"] == "txn-test-0001"
    assert 0.0 <= payload["fraud_probability"] <= 1.0
    assert payload["risk_label"] in {"low", "medium", "high"}
    assert payload["model_channel"] == "production"


def test_predict_batch(api_client: TestClient) -> None:
    second = dict(SAMPLE_TRANSACTION)
    second["transaction_id"] = "txn-test-0002"
    second["amount"] = 18.0
    second["is_international"] = 0
    second["card_present"] = 1
    response = api_client.post(
        "/v1/predict/batch",
        json={"transactions": [SAMPLE_TRANSACTION, second]},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["count"] == 2
    assert len(payload["predictions"]) == 2


def test_predict_validation_error(api_client: TestClient) -> None:
    bad = dict(SAMPLE_TRANSACTION)
    bad["hour_of_day"] = 42
    response = api_client.post("/v1/predict", json=bad)
    assert response.status_code == 422


def test_metrics_exposition(api_client: TestClient) -> None:
    api_client.post("/v1/predict", json=SAMPLE_TRANSACTION)
    response = api_client.get("/metrics")
    assert response.status_code == 200
    body = response.text
    assert "mlops_http_request_duration_seconds" in body
    assert "mlops_prediction_score" in body
    assert "mlops_prediction_class_total" in body
    assert "mlops_model_version_info" in body
    assert "mlops_prediction_errors_total" in body or "mlops_http_requests_total" in body


def test_canary_header_falls_back_without_canary_model(api_client: TestClient) -> None:
    response = api_client.post(
        "/v1/predict",
        json=SAMPLE_TRANSACTION,
        headers={"X-Model-Channel": "canary"},
    )
    assert response.status_code == 200
    assert response.json()["model_channel"] == "production"
