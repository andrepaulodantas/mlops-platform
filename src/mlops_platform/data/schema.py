"""Schema and quality validation for raw transaction tables."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from mlops_platform.constants import ID_COLUMN, RAW_FEATURE_COLUMNS, TARGET_COLUMN


@dataclass(frozen=True)
class SchemaIssue:
    """A single schema or quality violation."""

    column: str
    message: str


@dataclass
class SchemaReport:
    """Outcome of validating a transaction table."""

    n_rows: int
    n_fraud: int
    fraud_rate: float
    issues: list[SchemaIssue] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not self.issues


_RANGE_RULES: dict[str, tuple[float, float]] = {
    "amount": (0.01, 50_000.0),
    "hour_of_day": (0, 23),
    "merchant_category": (0, 9),
    "distance_from_home_km": (0.0, 20_000.0),
    "txn_count_24h": (0, 500),
    "avg_amount_7d": (0.01, 50_000.0),
    "is_international": (0, 1),
    "card_present": (0, 1),
    "account_age_days": (0, 20_000),
    "velocity_1h": (0, 200),
}


def validate_transactions(frame: pd.DataFrame, require_target: bool = True) -> SchemaReport:
    """Validate required columns, nulls, ranges, and optional class balance."""
    issues: list[SchemaIssue] = []
    required = [ID_COLUMN, *RAW_FEATURE_COLUMNS]
    if require_target:
        required.append(TARGET_COLUMN)

    missing = [column for column in required if column not in frame.columns]
    for column in missing:
        issues.append(SchemaIssue(column=column, message="missing required column"))

    if missing:
        return SchemaReport(n_rows=len(frame), n_fraud=0, fraud_rate=0.0, issues=issues)

    if frame[ID_COLUMN].duplicated().any():
        issues.append(SchemaIssue(column=ID_COLUMN, message="duplicate transaction identifiers"))

    for column in RAW_FEATURE_COLUMNS:
        series = frame[column]
        if series.isna().any():
            issues.append(SchemaIssue(column=column, message="contains null values"))
            continue
        if not pd.api.types.is_numeric_dtype(series):
            issues.append(SchemaIssue(column=column, message="must be numeric"))
            continue
        lower, upper = _RANGE_RULES[column]
        if float(series.min()) < lower or float(series.max()) > upper:
            issues.append(
                SchemaIssue(
                    column=column,
                    message=f"values outside accepted range [{lower}, {upper}]",
                )
            )

    n_fraud = 0
    fraud_rate = 0.0
    if require_target:
        target = frame[TARGET_COLUMN]
        if target.isna().any():
            issues.append(SchemaIssue(column=TARGET_COLUMN, message="contains null values"))
        unique = set(target.dropna().unique().tolist())
        if not unique.issubset({0, 1}):
            issues.append(SchemaIssue(column=TARGET_COLUMN, message="must be binary 0/1"))
        n_fraud = int(target.fillna(0).sum())
        fraud_rate = float(n_fraud / max(len(frame), 1))
        if fraud_rate < 0.01 or fraud_rate > 0.50:
            issues.append(
                SchemaIssue(
                    column=TARGET_COLUMN,
                    message=f"fraud rate {fraud_rate:.3f} is outside [0.01, 0.50]",
                )
            )

    return SchemaReport(
        n_rows=len(frame),
        n_fraud=n_fraud,
        fraud_rate=fraud_rate,
        issues=issues,
    )


def assert_valid(frame: pd.DataFrame, require_target: bool = True) -> SchemaReport:
    """Validate a frame and raise if any issue is found."""
    report = validate_transactions(frame, require_target=require_target)
    if not report.is_valid:
        details = "; ".join(f"{issue.column}: {issue.message}" for issue in report.issues)
        raise ValueError(f"Schema validation failed: {details}")
    return report
