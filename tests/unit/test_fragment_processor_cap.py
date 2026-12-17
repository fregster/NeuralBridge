"""FragmentProcessor caps compound commands and tells the user what was left out."""

from __future__ import annotations

import logging
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from homeassistant.components.conversation import ConversationInput
from homeassistant.core import Context

from custom_components.neuralbridge.const import COMPOUND_COMMAND_SEPARATOR, MAX_COMPOUND_FRAGMENTS
from custom_components.neuralbridge.fragment_processor import FragmentProcessor
from custom_components.neuralbridge.languages_loader import get_string

_STRINGS = {
    "fallback": "Sorry, that part failed.",
    "compound_truncated": "Only the first {count} were handled.",
}


def _input() -> ConversationInput:
    return ConversationInput(
        text="many commands",
        context=Context(),
        conversation_id="conv-1",
        device_id="dev",
        satellite_id=None,
        language="en",
        agent_id="conversation.neuralbridge",
    )


def _agent() -> MagicMock:
    agent = MagicMock()
    agent._localized.side_effect = lambda section, key: _STRINGS[key]

    async def _try(agents: list[dict[str, Any]], fragment_input: ConversationInput) -> str:
        return f"{fragment_input.text} done"

    agent._try_processing_agents = AsyncMock(side_effect=_try)
    agent._extract_response_text.side_effect = lambda result: result or ""
    agent._create_result.side_effect = lambda text, conv_id: (text, conv_id)
    return agent


async def test_fragments_beyond_cap_are_not_processed_and_user_is_told(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="custom_components.neuralbridge.fragment_processor")
    fragments = [f"c{i}" for i in range(MAX_COMPOUND_FRAGMENTS + 2)]
    agent = _agent()

    text, conv_id = await FragmentProcessor(agent)._process_compound_fragments(
        fragments, [{}], _input()
    )

    handled = [f"c{i} done" for i in range(MAX_COMPOUND_FRAGMENTS)]
    notice = f"Only the first {MAX_COMPOUND_FRAGMENTS} were handled."
    assert text == COMPOUND_COMMAND_SEPARATOR.join(handled) + " " + notice
    assert conv_id == "conv-1"
    assert agent._try_processing_agents.await_count == MAX_COMPOUND_FRAGMENTS
    # The debug log carries counts only, never the user's command text.
    messages = [r.getMessage() for r in caplog.records]
    assert any(str(MAX_COMPOUND_FRAGMENTS + 2) in m for m in messages)
    assert not any("c4" in m for m in messages)


async def test_exactly_the_cap_has_no_notice() -> None:
    fragments = [f"c{i}" for i in range(MAX_COMPOUND_FRAGMENTS)]
    text, _ = await FragmentProcessor(_agent())._process_compound_fragments(
        fragments, [{}], _input()
    )
    assert "Only the first" not in text
    assert text.count("done") == MAX_COMPOUND_FRAGMENTS


@pytest.mark.parametrize("language", ["en_gb", "en_us", "de", "fr", "es"])
def test_truncation_notice_is_translated_with_a_count_placeholder(language: str) -> None:
    notice = get_string(language, "responses", "compound_truncated")
    assert "{count}" in notice
    assert notice.format(count=3)
