"""Tests for schema validation."""

import pandas as pd

from mlops_platform.data.generate import generate_transactions
from mlops_platform.data.schema import assert_valid, validate_transactions


def test_missing_column_is_reported() -> None:
    frame = generate_transactions(80, seed=1).drop(columns=["amount"])
    report = validate_transactions(frame)
    assert not report.is_valid
    assert any(issue.column == "amount" for issue in report.issues)


def test_out_of_range_hour_fails() -> None:
    frame = generate_transactions(80, seed=2)
    frame.loc[0, "hour_of_day"] = 99
    report = validate_transactions(frame)
    assert not report.is_valid


def test_assert_valid_raises() -> None:
    frame = pd.DataFrame({"transaction_id": ["a"]})
    try:
        assert_valid(frame)
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "Schema validation failed" in str(exc)
