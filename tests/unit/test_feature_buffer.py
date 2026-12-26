"""Tests for the online feature buffer and PSI gauges."""

from mlops_platform.data.generate import generate_transactions
from mlops_platform.monitoring.feature_buffer import FeatureBuffer


def test_feature_buffer_requires_enough_rows() -> None:
    buffer = FeatureBuffer(maxlen=200)
    reference = generate_transactions(80, seed=1)
    buffer.add_frame(reference.head(10))
    assert buffer.psi_by_feature(reference) == {}


def test_feature_buffer_computes_psi() -> None:
    buffer = FeatureBuffer(maxlen=400)
    reference = generate_transactions(200, seed=4)
    production = generate_transactions(80, seed=5)
    buffer.add_frame(production)
    scores = buffer.psi_by_feature(reference)
    assert "amount" in scores
    assert scores["amount"] >= 0.0
