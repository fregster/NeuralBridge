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
    """The LLM's reply is returned; the LLM gets its own session, not the caller's id."""
    llms = await add_fake_llms("general_llm")
    llms[LLM].reply = "It is sunny."
    await setup_neuralbridge([integrated_agent(LLM, 1, "General")])

    result = await converse(hass, "how is the weather", conversation_id)

    assert speech(result) == "It is sunny."
    received = llms[LLM].received
    assert len(received) == 1
    assert received[0].conversation_id is None
    assert result.conversation_id
    if conversation_id is not None:
        assert result.conversation_id == conversation_id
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
