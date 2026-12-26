"""Integration coverage for Prometheus metric names after predictions."""

from fastapi.testclient import TestClient

from tests.conftest import SAMPLE_TRANSACTION


def test_prediction_metrics_include_class_and_errors_counter(api_client: TestClient) -> None:
    for _ in range(3):
        response = api_client.post("/v1/predict", json=SAMPLE_TRANSACTION)
        assert response.status_code == 200
    body = api_client.get("/metrics").text
    assert "mlops_prediction_class_total" in body
    assert "mlops_http_requests_total" in body
    assert 'path="/v1/predict"' in body
