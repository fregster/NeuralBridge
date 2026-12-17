"""ToxicityChecker keeps the more confident verdict of its two stages."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

from custom_components.neuralbridge.guard_rail_types import GuardRailResult
from custom_components.neuralbridge.toxicity_checker import ToxicityChecker


async def test_less_confident_detoxify_result_does_not_override_profanity() -> None:
    """A profanity hit below the early-exit level survives a less confident 'safe' verdict."""
    checker = ToxicityChecker()
    checker._profanity_available = True
    checker._detoxify_available = True
    profanity = GuardRailResult(is_safe=False, confidence=0.8, category="inappropriate")
    detoxify = GuardRailResult(is_safe=True, confidence=0.6)

    with (
        patch.object(checker, "_check_with_profanity", return_value=profanity),
        patch.object(
            checker, "_check_with_detoxify", new_callable=AsyncMock, return_value=detoxify
        ) as detox,
    ):
        result = await checker.check("text")

    detox.assert_awaited_once()
    assert result is profanity


async def test_equally_confident_detoxify_result_keeps_earlier_verdict() -> None:
    """Ties keep the earlier stage: only a strictly more confident result replaces it."""
    checker = ToxicityChecker()
    checker._detoxify_available = True
    tie = GuardRailResult(is_safe=False, confidence=0.5, category="harmful")

    with patch.object(checker, "_check_with_detoxify", new_callable=AsyncMock, return_value=tie):
        result = await checker.check("text")

    assert result.is_safe is True
    assert result.confidence == 0.5
