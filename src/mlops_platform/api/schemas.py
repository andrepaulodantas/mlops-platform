"""Pydantic v2 request and response models for the inference API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class TransactionFeatures(BaseModel):
    """Raw transaction attributes accepted by the scoring endpoints."""

    transaction_id: str | None = Field(default=None, max_length=64)
    amount: float = Field(gt=0, le=50_000)
    hour_of_day: int = Field(ge=0, le=23)
    merchant_category: int = Field(ge=0, le=9)
    distance_from_home_km: float = Field(ge=0, le=20_000)
    txn_count_24h: int = Field(ge=0, le=500)
    avg_amount_7d: float = Field(gt=0, le=50_000)
    is_international: int = Field(ge=0, le=1)
    card_present: int = Field(ge=0, le=1)
    account_age_days: int = Field(ge=0, le=20_000)
    velocity_1h: int = Field(ge=0, le=200)


class ShadowScore(BaseModel):
    """Shadow model score returned alongside the primary decision."""

    fraud_probability: float
    is_fraud: bool
    risk_label: str
    model_version: str
    model_channel: str


class PredictResponse(BaseModel):
    """Single prediction response."""

    transaction_id: str | None
    fraud_probability: float
    is_fraud: bool
    risk_label: str
    model_version: str
    model_channel: str
    shadow: ShadowScore | None = None


class BatchPredictRequest(BaseModel):
    """Batch scoring request."""

    transactions: list[TransactionFeatures] = Field(min_length=1, max_length=500)


class BatchPredictResponse(BaseModel):
    """Batch scoring response."""

    predictions: list[PredictResponse]
    count: int
    model_channel: str


class HealthResponse(BaseModel):
    status: str
    service: str


class ReadyResponse(BaseModel):
    status: str
    model_loaded: bool
    channels: list[str]


class ModelInfoResponse(BaseModel):
    model_name: str
    model_version: str
    algorithm: str
    feature_columns: list[str]
    trained_at: str
    metrics: dict[str, float]
    threshold: float
    source: str
    channels: list[str]
    canary_traffic_percent: int
    shadow_enabled: bool
