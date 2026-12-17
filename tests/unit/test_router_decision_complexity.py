"""Router complexity scores: only an exact 0 blocks; other values round and clamp."""

from __future__ import annotations

import json

import pytest

from custom_components.neuralbridge.router_decision import _parse_router_response


def _complexity(raw: float) -> int | None:
    decision = _parse_router_response(json.dumps({"local_ha": False, "complexity": raw}))
    return None if decision is None else decision.complexity


@pytest.mark.parametrize("raw", [0, 0.0, -0.0])
def test_exact_zero_is_block_signal(raw: float) -> None:
    assert _complexity(raw) == 0


@pytest.mark.parametrize("raw", [0.5, 0.01, 0.4999, 1e-9])
def test_fraction_between_zero_and_one_does_not_block(raw: float) -> None:
    """A model rounding error must never turn into the block signal."""
    assert _complexity(raw) == 1


@pytest.mark.parametrize("raw", [-0.5, -0.4, -1, -1e9])
def test_negative_scores_clamp_to_minimum(raw: float) -> None:
    """Negative scores are below range: clamp up, never block or skip routing."""
    assert _complexity(raw) == 1


@pytest.mark.parametrize(
    ("raw", "expected"), [(1.4, 1), (1.6, 2), (42.9, 43), (99.6, 100), (100.4, 100), (250.0, 100)]
)
def test_other_scores_round_to_nearest_and_clamp(raw: float, expected: int) -> None:
    assert _complexity(raw) == expected
