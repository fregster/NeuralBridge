"""Unit tests for fragment_processor: compound-command fragment dispatch and joining."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

from homeassistant.components.conversation import ConversationInput
from homeassistant.core import Context

from custom_components.neuralbridge.const import COMPOUND_COMMAND_SEPARATOR
from custom_components.neuralbridge.fragment_processor import (
    FragmentProcessor,
    FragmentProcessorProtocol,
)

_FALLBACK = "Sorry, that part failed."
_AGENTS: list[dict[str, Any]] = [{"agent_name": "a"}]


def _input(text: str = "a and b", conversation_id: str | None = "conv-1") -> ConversationInput:
    return ConversationInput(
        text=text,
        context=Context(),
        conversation_id=conversation_id,
        device_id="dev",
        satellite_id=None,
        language="en",
        agent_id="conversation.neuralbridge",
    )


def _agent(responses: dict[str, str | None]) -> MagicMock:
    """A fake owning agent whose pipeline answers each fragment from *responses*."""
    agent = MagicMock()
    agent._localized.return_value = _FALLBACK

    async def _try(agents: list[dict[str, Any]], fragment_input: ConversationInput) -> Any:
        return responses.get(fragment_input.text)

    agent._try_processing_agents = AsyncMock(side_effect=_try)
    agent._extract_response_text.side_effect = lambda result: result or ""
    agent._create_result.side_effect = lambda text, conv_id: (text, conv_id)
    return agent


def test_processor_satisfies_protocol() -> None:
    assert isinstance(FragmentProcessor(MagicMock()), FragmentProcessorProtocol)


async def test_joins_fragment_responses_in_order() -> None:
    agent = _agent({"a": "A done", "b": "B done"})
    result = await FragmentProcessor(agent)._process_compound_fragments(
        ["a", "b"], _AGENTS, _input()
    )
    assert result == (f"A done{COMPOUND_COMMAND_SEPARATOR}B done", "conv-1")


async def test_failed_fragment_uses_localised_fallback() -> None:
    agent = _agent({"a": "A done", "b": None})
    result = await FragmentProcessor(agent)._process_compound_fragments(
        ["a", "b"], _AGENTS, _input()
    )
    assert result == (f"A done{COMPOUND_COMMAND_SEPARATOR}{_FALLBACK}", "conv-1")
    agent._localized.assert_called_once_with("responses", "fallback")


async def test_each_fragment_gets_its_own_input_copy() -> None:
    agent = _agent({"a": "x", "b": "y"})
    original = _input("a and b")
    await FragmentProcessor(agent)._process_compound_fragments(["a", "b"], _AGENTS, original)
    sent = [call.args[1] for call in agent._try_processing_agents.await_args_list]
    assert [s.text for s in sent] == ["a", "b"]
    assert all(s.conversation_id == "conv-1" and s.device_id == "dev" for s in sent)
    assert all(call.args[0] is _AGENTS for call in agent._try_processing_agents.await_args_list)
    assert original.text == "a and b"


async def test_single_fragment_has_no_separator() -> None:
    agent = _agent({"only": "Done"})
    result = await FragmentProcessor(agent)._process_compound_fragments(["only"], _AGENTS, _input())
    assert result == ("Done", "conv-1")


async def test_all_fragments_failing_still_answers_each() -> None:
    agent = _agent({})
    result = await FragmentProcessor(agent)._process_compound_fragments(
        ["a", "b", "c"], _AGENTS, _input(conversation_id=None)
    )
    assert result == (COMPOUND_COMMAND_SEPARATOR.join([_FALLBACK] * 3), None)
