"""Tests for the model promotion quality gate."""

from mlops_platform.pipelines.promote import evaluate_gate


def test_gate_promotes_when_thresholds_are_met() -> None:
    decision = evaluate_gate(
        {"roc_auc": 0.93, "f1": 0.81},
        min_roc_auc=0.88,
        min_f1=0.70,
        model_version="1.0.0",
    )
    assert decision.promoted
    assert decision.reasons == []


def test_gate_rejects_low_auc() -> None:
    decision = evaluate_gate(
        {"roc_auc": 0.70, "f1": 0.81},
        min_roc_auc=0.88,
        min_f1=0.70,
        model_version="1.0.0",
    )
    assert not decision.promoted
    assert any("roc_auc" in reason for reason in decision.reasons)


def test_gate_rejects_low_f1() -> None:
    decision = evaluate_gate(
        {"roc_auc": 0.93, "f1": 0.40},
        min_roc_auc=0.88,
        min_f1=0.70,
        model_version="1.0.0",
    )
    assert not decision.promoted
    assert any("f1" in reason for reason in decision.reasons)
