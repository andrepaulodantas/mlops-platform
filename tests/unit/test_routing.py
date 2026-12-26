"""Tests for canary and shadow routing."""

from mlops_platform.config import Settings
from mlops_platform.models.routing import resolve_routing


def test_header_forces_canary_when_available() -> None:
    settings = Settings(canary_traffic_percent=0, shadow_enabled=False)
    decision = resolve_routing(settings, "canary", "req-1", True, False)
    assert decision.primary_channel == "canary"
    assert decision.reason == "header_canary"


def test_header_shadow_keeps_production_primary() -> None:
    settings = Settings(shadow_enabled=False)
    decision = resolve_routing(settings, "shadow", "req-2", True, True)
    assert decision.primary_channel == "production"
    assert decision.shadow_enabled


def test_config_split_can_select_canary() -> None:
    settings = Settings(canary_traffic_percent=100, shadow_enabled=False)
    decision = resolve_routing(settings, "auto", "req-3", True, False)
    assert decision.primary_channel == "canary"


def test_missing_canary_falls_back_to_production() -> None:
    settings = Settings(canary_traffic_percent=100)
    decision = resolve_routing(settings, "canary", "req-4", False, False)
    assert decision.primary_channel == "production"
