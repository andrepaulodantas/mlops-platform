"""Prometheus instrumentation for the inference API."""

from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

REQUEST_LATENCY = Histogram(
    "mlops_http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "path"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
REQUEST_COUNT = Counter(
    "mlops_http_requests_total",
    "Total HTTP requests",
    ["method", "path", "status"],
)
PREDICTION_ERRORS = Counter(
    "mlops_prediction_errors_total",
    "Prediction failures",
    ["reason"],
)
PREDICTION_SCORE = Histogram(
    "mlops_prediction_score",
    "Distribution of fraud probabilities",
    ["channel"],
    buckets=(0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0),
)
PREDICTION_CLASS = Counter(
    "mlops_prediction_class_total",
    "Predicted class counts",
    ["channel", "risk_label", "is_fraud"],
)
MODEL_VERSION_INFO = Gauge(
    "mlops_model_version_info",
    "Loaded model version information",
    ["channel", "version", "source"],
)
FEATURE_DRIFT_PSI = Gauge(
    "mlops_feature_drift_psi",
    "Population Stability Index for served features",
    ["feature"],
)
IN_FLIGHT = Gauge("mlops_http_in_flight_requests", "In-flight HTTP requests")


def metrics_payload() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST


def observe_prediction(channel: str, probability: float, risk: str, is_fraud: bool) -> None:
    PREDICTION_SCORE.labels(channel=channel).observe(probability)
    PREDICTION_CLASS.labels(
        channel=channel,
        risk_label=risk,
        is_fraud=str(is_fraud).lower(),
    ).inc()


def set_model_version(channel: str, version: str, source: str) -> None:
    MODEL_VERSION_INFO.labels(channel=channel, version=version, source=source).set(1)


def set_drift_psi(feature: str, psi: float) -> None:
    FEATURE_DRIFT_PSI.labels(feature=feature).set(psi)
