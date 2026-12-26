"""Tests for deterministic dataset generation."""

from mlops_platform.data.generate import generate_transactions
from mlops_platform.data.schema import validate_transactions


def test_generate_is_deterministic() -> None:
    first = generate_transactions(200, seed=11)
    second = generate_transactions(200, seed=11)
    assert first.equals(second)


def test_generate_schema_is_valid() -> None:
    frame = generate_transactions(400, seed=3, fraud_rate_target=0.12)
    report = validate_transactions(frame)
    assert report.is_valid
    assert 0.05 <= report.fraud_rate <= 0.25


def test_generate_rejects_tiny_samples() -> None:
    try:
        generate_transactions(10, seed=1)
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "n_samples" in str(exc)
