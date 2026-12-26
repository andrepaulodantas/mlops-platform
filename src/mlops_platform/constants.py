"""Shared feature names, labels, and scoring thresholds."""

from typing import Final

RAW_FEATURE_COLUMNS: Final[tuple[str, ...]] = (
    "amount",
    "hour_of_day",
    "merchant_category",
    "distance_from_home_km",
    "txn_count_24h",
    "avg_amount_7d",
    "is_international",
    "card_present",
    "account_age_days",
    "velocity_1h",
)

ENGINEERED_FEATURE_COLUMNS: Final[tuple[str, ...]] = (
    "log_amount",
    "amount_to_avg_ratio",
    "is_night",
    "high_velocity",
    "young_account",
)

MODEL_FEATURE_COLUMNS: Final[tuple[str, ...]] = RAW_FEATURE_COLUMNS + ENGINEERED_FEATURE_COLUMNS

TARGET_COLUMN: Final[str] = "is_fraud"
ID_COLUMN: Final[str] = "transaction_id"

MERCHANT_CATEGORIES: Final[tuple[str, ...]] = (
    "grocery",
    "fuel",
    "restaurant",
    "electronics",
    "travel",
    "gaming",
    "jewelry",
    "pharmacy",
    "fashion",
    "crypto",
)

RISK_LOW_THRESHOLD: Final[float] = 0.30
RISK_HIGH_THRESHOLD: Final[float] = 0.70

MODEL_NAME: Final[str] = "fraud-risk-scorer"
