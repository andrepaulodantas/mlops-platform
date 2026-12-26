"""HTTP routes for health, metrics, model info, and prediction."""

from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, Header, HTTPException, Request, Response

from mlops_platform.api.metrics import (
    PREDICTION_ERRORS,
    metrics_payload,
    observe_prediction,
    set_drift_psi,
)
from mlops_platform.api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictResponse,
    ReadyResponse,
    ShadowScore,
    TransactionFeatures,
)
from mlops_platform.constants import RAW_FEATURE_COLUMNS
from mlops_platform.models.predictor import score_loaded_model
from mlops_platform.models.routing import resolve_routing

router = APIRouter()


def _frame_from_transactions(transactions: list[TransactionFeatures]) -> pd.DataFrame:
    rows = [item.model_dump() for item in transactions]
    frame = pd.DataFrame(rows)
    return frame.loc[:, list(RAW_FEATURE_COLUMNS)]


def _predict_batch(
    request: Request,
    transactions: list[TransactionFeatures],
    header_channel: str | None,
) -> list[PredictResponse]:
    registry = request.app.state.registry
    settings = request.app.state.settings
    if not registry.ready:
        PREDICTION_ERRORS.labels(reason="model_not_ready").inc()
        raise HTTPException(status_code=503, detail="model_not_ready")

    request_key = transactions[0].transaction_id or request.state.request_id
    decision = resolve_routing(
        settings=settings,
        header_channel=header_channel,
        request_key=request_key,
        canary_available="canary" in registry.available_channels(),
        shadow_available="shadow" in registry.available_channels()
        or "canary" in registry.available_channels(),
    )
    primary = registry.get(decision.primary_channel)
    frame = _frame_from_transactions(transactions)
    try:
        scores = score_loaded_model(primary, frame)
    except Exception as exc:
        PREDICTION_ERRORS.labels(reason="scoring_failure").inc()
        raise HTTPException(status_code=500, detail="scoring_failure") from exc

    shadow_scores = None
    if decision.shadow_enabled:
        shadow_channel = "shadow" if "shadow" in registry.available_channels() else "canary"
        shadow_scores = score_loaded_model(registry.get(shadow_channel), frame)

    request.app.state.feature_buffer.add_frame(frame)
    if registry.reference_features is not None:
        psi_scores = request.app.state.feature_buffer.psi_by_feature(registry.reference_features)
        for feature, psi in psi_scores.items():
            set_drift_psi(feature, psi)

    responses: list[PredictResponse] = []
    for index, score in enumerate(scores):
        observe_prediction(
            channel=score.model_channel,
            probability=score.fraud_probability,
            risk=score.risk_label,
            is_fraud=score.is_fraud,
        )
        shadow_payload = None
        if shadow_scores is not None:
            shadow = shadow_scores[index]
            shadow_payload = ShadowScore(
                fraud_probability=shadow.fraud_probability,
                is_fraud=shadow.is_fraud,
                risk_label=shadow.risk_label,
                model_version=shadow.model_version,
                model_channel=shadow.model_channel,
            )
        responses.append(
            PredictResponse(
                transaction_id=transactions[index].transaction_id,
                fraud_probability=score.fraud_probability,
                is_fraud=score.is_fraud,
                risk_label=score.risk_label,
                model_version=score.model_version,
                model_channel=score.model_channel,
                shadow=shadow_payload,
            )
        )
    return responses


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    return HealthResponse(status="ok", service=request.app.state.settings.app_name)


@router.get("/ready", response_model=ReadyResponse)
def ready(request: Request) -> ReadyResponse:
    registry = request.app.state.registry
    if not registry.ready:
        raise HTTPException(status_code=503, detail="model_not_ready")
    return ReadyResponse(
        status="ready",
        model_loaded=True,
        channels=registry.available_channels(),
    )


@router.get("/metrics")
def metrics() -> Response:
    payload, content_type = metrics_payload()
    return Response(content=payload, media_type=content_type)


@router.get("/v1/model/info", response_model=ModelInfoResponse)
def model_info(request: Request) -> ModelInfoResponse:
    registry = request.app.state.registry
    settings = request.app.state.settings
    if not registry.ready:
        raise HTTPException(status_code=503, detail="model_not_ready")
    loaded = registry.get("production")
    metadata = loaded.metadata
    return ModelInfoResponse(
        model_name=metadata.model_name,
        model_version=metadata.model_version,
        algorithm=metadata.algorithm,
        feature_columns=metadata.feature_columns,
        trained_at=metadata.trained_at,
        metrics=metadata.metrics,
        threshold=metadata.threshold,
        source=loaded.source,
        channels=registry.available_channels(),
        canary_traffic_percent=settings.canary_traffic_percent,
        shadow_enabled=settings.shadow_enabled,
    )


@router.post("/v1/predict", response_model=PredictResponse)
def predict(
    payload: TransactionFeatures,
    request: Request,
    x_model_channel: str | None = Header(default=None, alias="X-Model-Channel"),
) -> PredictResponse:
    return _predict_batch(request, [payload], x_model_channel)[0]


@router.post("/v1/predict/batch", response_model=BatchPredictResponse)
def predict_batch(
    payload: BatchPredictRequest,
    request: Request,
    x_model_channel: str | None = Header(default=None, alias="X-Model-Channel"),
) -> BatchPredictResponse:
    predictions = _predict_batch(request, payload.transactions, x_model_channel)
    return BatchPredictResponse(
        predictions=predictions,
        count=len(predictions),
        model_channel=predictions[0].model_channel,
    )
