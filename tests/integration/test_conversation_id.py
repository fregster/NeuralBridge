"""End-to-end: every turn has a real HA conversation id, and state is kept per conversation.

A conversation started without an id gets one from HA's chat session. Follow-up
turns with that id reach session memory; pending high-stakes confirmations belong
to one conversation only; and each downstream HA agent keeps its own session.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from custom_components.neuralbridge.languages_loader import get_string

from .agent_configs import OLLAMA_MODEL, OLLAMA_URL, integrated_agent, ollama_agent
from .conversation_client import converse, speech

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from homeassistant.core import HomeAssistant
    from pytest_homeassistant_custom_component.test_util.aiohttp import AiohttpClientMocker

LLM = "conversation.general_llm"
CHAT_URL = f"{OLLAMA_URL}/api/chat"


async def test_follow_up_turn_reaches_session_memory(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    setup_neuralbridge: Callable[..., Awaitable[Any]],
) -> None:
    """The second turn, sent with the returned id, carries the first turn as history."""
    aioclient_mock.post(
        CHAT_URL,
        json={"model": OLLAMA_MODEL, "message": {"role": "assistant", "content": "Hello Sam"}},
    )
    await setup_neuralbridge([ollama_agent(1)])

    first = await converse(hass, "my name is Sam")
    second = await converse(hass, "what is my name", first.conversation_id)

    assert first.conversation_id
    assert second.conversation_id == first.conversation_id
    bodies = [c[2] for c in aioclient_mock.mock_calls if str(c[1]) == CHAT_URL]
    history = [(m["role"], m["content"]) for m in bodies[1]["messages"]]
    assert ("assistant", "Hello Sam") in history
    assert any(role == "user" and "my name is Sam" in text for role, text in history)


async def test_new_conversation_has_no_history(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    setup_neuralbridge: Callable[..., Awaitable[Any]],
) -> None:
    """A second caller without an id gets a new conversation, not the first one's memory."""
    aioclient_mock.post(
        CHAT_URL,
        json={"model": OLLAMA_MODEL, "message": {"role": "assistant", "content": "Hello Sam"}},
    )
    await setup_neuralbridge([ollama_agent(1)])

    first = await converse(hass, "my name is Sam")
    second = await converse(hass, "what is my name")

    assert second.conversation_id != first.conversation_id
    bodies = [c[2] for c in aioclient_mock.mock_calls if str(c[1]) == CHAT_URL]
    assert all("my name is Sam" not in m["content"] for m in bodies[1]["messages"])


async def test_fallback_result_carries_the_conversation_id(
    hass: HomeAssistant,
    add_fake_llms: Callable[..., Awaitable[Any]],
    setup_neuralbridge: Callable[..., Awaitable[Any]],
) -> None:
    """When every agent fails, the fallback answer still continues the conversation."""
    llms = await add_fake_llms("general_llm")
    llms[LLM].reply = RuntimeError("model crashed")
    await setup_neuralbridge([integrated_agent(LLM, 1, "General")])

    first = await converse(hass, "how is the weather")
    second = await converse(hass, "and tomorrow", first.conversation_id)

    assert speech(first) == get_string("en", "responses", "fallback")
    assert first.conversation_id
    assert second.conversation_id == first.conversation_id


async def test_downstream_agent_keeps_its_own_session(
    hass: HomeAssistant,
    add_fake_llms: Callable[..., Awaitable[Any]],
    setup_neuralbridge: Callable[..., Awaitable[Any]],
) -> None:
    """The LLM never sees NeuralBridge's id; turn 2 continues the LLM's own session."""
    llms = await add_fake_llms("general_llm")
    await setup_neuralbridge([integrated_agent(LLM, 1, "General")])

    first = await converse(hass, "hello")
    await converse(hass, "again", first.conversation_id)
    other = await converse(hass, "hello from elsewhere")

    first_id, follow_up_id, other_id = (r.conversation_id for r in llms[LLM].received)
    assert first_id is None
    assert follow_up_id
    assert follow_up_id != first.conversation_id
    assert other_id is None
    assert other.conversation_id != first.conversation_id
