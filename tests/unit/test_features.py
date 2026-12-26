"""Tests for feature engineering."""

from mlops_platform.constants import MODEL_FEATURE_COLUMNS
from mlops_platform.data.features import engineer_features, model_matrix
from mlops_platform.data.generate import generate_transactions


def test_engineered_columns_are_present() -> None:
    frame = generate_transactions(60, seed=5)
    engineered = engineer_features(frame)
    for column in MODEL_FEATURE_COLUMNS:
        assert column in engineered.columns


def test_night_and_ratio_logic() -> None:
    frame = generate_transactions(60, seed=6)
    frame.loc[0, "hour_of_day"] = 23
    frame.loc[0, "amount"] = 100.0
    frame.loc[0, "avg_amount_7d"] = 50.0
    engineered = engineer_features(frame)
    assert int(engineered.loc[0, "is_night"]) == 1
    assert float(engineered.loc[0, "amount_to_avg_ratio"]) == 2.0


def test_model_matrix_is_numeric_and_ordered() -> None:
    matrix = model_matrix(generate_transactions(60, seed=8))
    assert list(matrix.columns) == list(MODEL_FEATURE_COLUMNS)
    assert matrix.dtypes.map(lambda dtype: dtype.kind == "f").all()
