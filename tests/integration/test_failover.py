"""End-to-end: processing agents fail over in priority order."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from homeassistant.exceptions import HomeAssistantError

from custom_components.neuralbridge.languages_loader import get_string

from .agent_configs import integrated_agent
from .conversation_client import converse, speech

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from homeassistant.core import HomeAssistant

BROKEN = "conversation.broken_llm"
SILENT = "conversation.silent_llm"
WORKING = "conversation.working_llm"


async def test_failover_skips_crashing_and_empty_agents(
    hass: HomeAssistant,
    add_fake_llms: Callable[..., Awaitable[Any]],
    setup_neuralbridge: Callable[..., Awaitable[Any]],
) -> None:
    """An agent that crashes and one that returns no speech are skipped; the next answers."""
    llms = await add_fake_llms("broken_llm", "silent_llm", "working_llm")
    llms[BROKEN].reply = RuntimeError("model crashed")
    llms[SILENT].reply = ""
    llms[WORKING].reply = "the answer"
    await setup_neuralbridge(
        [
            integrated_agent(BROKEN, 1, "Broken"),
            integrated_agent(SILENT, 2, "Silent"),
            integrated_agent(WORKING, 3, "Working"),
        ]
    )

    result = await converse(hass, "what is the meaning of life")

    assert speech(result) == "the answer"
    assert len(llms[BROKEN].received) == 1
    assert len(llms[SILENT].received) == 1
    assert len(llms[WORKING].received) == 1


async def test_all_agents_failing_returns_fallback_speech(
    hass: HomeAssistant,
    add_fake_llms: Callable[..., Awaitable[Any]],
    setup_neuralbridge: Callable[..., Awaitable[Any]],
) -> None:
    """When every agent fails the user hears the localised fallback, not an exception."""
    llms = await add_fake_llms("broken_llm")
    llms[BROKEN].reply = RuntimeError("model crashed")
    await setup_neuralbridge([integrated_agent(BROKEN, 1, "Broken")])

    result = await converse(hass, "what is the meaning of life")

    assert speech(result) == get_string("en", "responses", "fallback")


@pytest.mark.xfail(
    strict=True,
    reason=(
        "HA bug exposed by the real tier: HA turns a HomeAssistantError raised by a "
        "conversation agent into an error IntentResponse whose speech is the error "
        "message. NeuralBridge accepts it as an answer instead of failing over "
        "(llm_agent_proxy._process_integrated does not check response_type == 'error')."
    ),
)
async def test_failover_on_agent_error_response(
    hass: HomeAssistant,
    add_fake_llms: Callable[..., Awaitable[Any]],
    setup_neuralbridge: Callable[..., Awaitable[Any]],
) -> None:
    """An agent whose integration raises HomeAssistantError is failed over, not spoken."""
    llms = await add_fake_llms("broken_llm", "working_llm")
    llms[BROKEN].reply = HomeAssistantError("Sorry, I had a problem talking to the server")
    llms[WORKING].reply = "the answer"
    await setup_neuralbridge(
        [integrated_agent(BROKEN, 1, "Broken"), integrated_agent(WORKING, 2, "Working")]
    )

    result = await converse(hass, "what is the meaning of life")

    assert speech(result) == "the answer"
