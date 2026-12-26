"""Canary and shadow routing decisions for inference traffic."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Literal

from mlops_platform.config import Settings

Channel = Literal["production", "canary", "shadow"]
VALID_CHANNELS = {"production", "canary", "shadow", "auto"}


@dataclass(frozen=True)
class RoutingDecision:
    """Resolved serving channel and whether a shadow score should be computed."""

    primary_channel: Channel
    shadow_enabled: bool
    reason: str


def _stable_bucket(key: str) -> int:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 100


def resolve_routing(
    settings: Settings,
    header_channel: str | None,
    request_key: str,
    canary_available: bool,
    shadow_available: bool,
) -> RoutingDecision:
    """Resolve canary/shadow routing from headers and service configuration."""
    requested = (header_channel or "auto").strip().lower()
    if requested not in VALID_CHANNELS:
        requested = "auto"

    shadow = bool(settings.shadow_enabled and shadow_available)

    if requested == "shadow":
        return RoutingDecision(
            primary_channel="production",
            shadow_enabled=shadow_available,
            reason="header_shadow",
        )
    if requested == "canary" and canary_available:
        return RoutingDecision(
            primary_channel="canary",
            shadow_enabled=shadow,
            reason="header_canary",
        )
    if requested == "production":
        return RoutingDecision(
            primary_channel="production",
            shadow_enabled=shadow,
            reason="header_production",
        )

    if canary_available and settings.canary_traffic_percent > 0:
        bucket = _stable_bucket(request_key)
        if bucket < settings.canary_traffic_percent:
            return RoutingDecision(
                primary_channel="canary",
                shadow_enabled=shadow,
                reason="config_canary_split",
            )

    return RoutingDecision(primary_channel="production", shadow_enabled=shadow, reason="default")
