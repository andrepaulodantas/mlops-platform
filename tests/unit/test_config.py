"""Tests for configuration loading."""

from pathlib import Path

from mlops_platform.config import load_params


def test_load_params_reads_mapping(tmp_path: Path) -> None:
    path = tmp_path / "params.yaml"
    path.write_text("data:\n  seed: 7\n", encoding="utf-8")
    payload = load_params(path)
    assert payload["data"]["seed"] == 7


def test_load_params_missing_file(tmp_path: Path) -> None:
    try:
        load_params(tmp_path / "missing.yaml")
        raise AssertionError("expected FileNotFoundError")
    except FileNotFoundError:
        pass
