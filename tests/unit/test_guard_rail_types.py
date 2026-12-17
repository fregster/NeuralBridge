"""Unit tests for guard_rail_types: the GuardRailResult value type."""

from __future__ import annotations

import dataclasses

from custom_components.neuralbridge.guard_rail_types import GuardRailResult


def test_safe_result_defaults() -> None:
    result = GuardRailResult(is_safe=True, confidence=1.0)
    assert result.category is None
    assert result.reason is None
    assert result.matched_pattern is None


def test_unsafe_result_carries_details() -> None:
    result = GuardRailResult(
        is_safe=False,
        confidence=0.9,
        category="harmful",
        reason="matched a blocked pattern",
        matched_pattern=r"\bbomb\b",
    )
    assert (result.category, result.reason, result.matched_pattern) == (
        "harmful",
        "matched a blocked pattern",
        r"\bbomb\b",
    )


def test_field_order_and_names_are_stable() -> None:
    """Positional construction is used by checkers; the field order is part of the API."""
    assert [f.name for f in dataclasses.fields(GuardRailResult)] == [
        "is_safe",
        "confidence",
        "category",
        "reason",
        "matched_pattern",
    ]


def test_value_equality() -> None:
    assert GuardRailResult(False, 0.5, "x") == GuardRailResult(False, 0.5, "x")
    assert GuardRailResult(False, 0.5, "x") != GuardRailResult(True, 0.5, "x")
