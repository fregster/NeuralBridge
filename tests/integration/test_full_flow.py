"""End-to-end: a request through the NeuralBridge entity reaches an HA LLM entity and back.

Exercises both ways the Assist pipeline calls NeuralBridge: through the
conversation manager and through the real ``conversation.process`` service.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from .agent_configs import integrated_agent
from .conversation_client import NEURALBRIDGE_ENTITY_ID, converse, speech

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from homeassistant.core import HomeAssistant

LLM = "conversation.general_llm"


@pytest.mark.parametrize("conversation_id", [None, "conv-123"])
async def test_single_integrated_agent_round_trip(
    hass: HomeAssistant,
    add_fake_llms: Callable[..., Awaitable[Any]],
    setup_neuralbridge: Callable[..., Awaitable[Any]],
    conversation_id: str | None,
) -> None:
    """The LLM's reply is returned and the caller's conversation_id is forwarded as-is."""
    llms = await add_fake_llms("general_llm")
    llms[LLM].reply = "It is sunny."
    await setup_neuralbridge([integrated_agent(LLM, 1, "General")])

    result = await converse(hass, "how is the weather", conversation_id)

    assert speech(result) == "It is sunny."
    received = llms[LLM].received
    assert len(received) == 1
    assert received[0].conversation_id == conversation_id
    assert received[0].language == "en"


async def test_conversation_process_service_targets_neuralbridge(
    hass: HomeAssistant,
    add_fake_llms: Callable[..., Awaitable[Any]],
    setup_neuralbridge: Callable[..., Awaitable[Any]],
) -> None:
    """``conversation.process`` with agent_id=NeuralBridge returns the LLM's reply."""
    llms = await add_fake_llms("general_llm")
    llms[LLM].reply = "It is sunny."
    await setup_neuralbridge([integrated_agent(LLM, 1, "General")])

    response = await hass.services.async_call(
        "conversation",
        "process",
        {"text": "how is the weather", "agent_id": NEURALBRIDGE_ENTITY_ID},
        blocking=True,
        return_response=True,
    )

    assert response is not None
    assert response["response"]["speech"]["plain"]["speech"] == "It is sunny."


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Gap exposed by the real tier: when the caller sends no conversation_id, "
        "NeuralBridge echoes None back instead of starting an HA chat session "
        "(chat_session.async_get_chat_session) and returning its id, so a follow-up "
        "turn cannot continue the conversation, session memory is skipped, and "
        "pending confirmations fall back to a shared 'default' key."
    ),
)
async def test_new_conversation_gets_an_id(
    hass: HomeAssistant,
    add_fake_llms: Callable[..., Awaitable[Any]],
    setup_neuralbridge: Callable[..., Awaitable[Any]],
) -> None:
    """A conversation started without an id is given one, as HA's own agents do."""
    await add_fake_llms("general_llm")
    await setup_neuralbridge([integrated_agent(LLM, 1, "General")])

    result = await converse(hass, "how is the weather")

    assert result.conversation_id
