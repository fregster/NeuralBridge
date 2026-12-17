"""End-to-end: set up, unload and reload a NeuralBridge entry without leaving anything behind."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from homeassistant.config_entries import ConfigEntryState
from homeassistant.const import STATE_UNAVAILABLE

from custom_components.neuralbridge.const import (
    DOMAIN,
    SERVICE_CLEAR_CONVERSATION,
    SERVICE_CLEAR_PREFERENCES,
    SERVICE_MANAGE_PREFERENCE,
    SERVICE_RUN_BENCHMARK,
)

from .agent_configs import integrated_agent
from .conversation_client import NEURALBRIDGE_ENTITY_ID, converse, speech

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from homeassistant.core import HomeAssistant

LLM = "conversation.general_llm"
SERVICES = (
    SERVICE_CLEAR_CONVERSATION,
    SERVICE_RUN_BENCHMARK,
    SERVICE_CLEAR_PREFERENCES,
    SERVICE_MANAGE_PREFERENCE,
)


def _live_benchmark_tasks() -> list[asyncio.Task[Any]]:
    """Return NeuralBridge benchmark warm-up tasks that are still running."""
    return [
        task
        for task in asyncio.all_tasks()
        if "_warm_up_then_probe" in task.get_coro().__qualname__ and not task.done()
    ]


async def test_setup_unload_reload(
    hass: HomeAssistant,
    add_fake_llms: Callable[..., Awaitable[Any]],
    setup_neuralbridge: Callable[..., Awaitable[Any]],
) -> None:
    """Unload stops the entity and benchmark tasks; actions stay registered (action-setup)."""
    llms = await add_fake_llms("general_llm")
    llms[LLM].reply = "hello"
    entry = await setup_neuralbridge([integrated_agent(LLM, 1, "General")])

    assert all(hass.services.has_service(DOMAIN, svc) for svc in SERVICES)
    assert hass.states.get(NEURALBRIDGE_ENTITY_ID) is not None
    assert len(_live_benchmark_tasks()) == 1

    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()

    assert entry.state is ConfigEntryState.NOT_LOADED
    # Actions are registered once in async_setup and outlive the entry (action-setup).
    assert all(hass.services.has_service(DOMAIN, svc) for svc in SERVICES)
    assert hass.states.get(NEURALBRIDGE_ENTITY_ID).state == STATE_UNAVAILABLE
    assert _live_benchmark_tasks() == []
    assert DOMAIN not in hass.data or entry.entry_id not in hass.data[DOMAIN]

    assert await hass.config_entries.async_setup(entry.entry_id)
    assert entry.state is ConfigEntryState.LOADED
    assert all(hass.services.has_service(DOMAIN, svc) for svc in SERVICES)
    assert speech(await converse(hass, "say hello")) == "hello"

    assert await hass.config_entries.async_reload(entry.entry_id)
    assert entry.state is ConfigEntryState.LOADED
    assert len(_live_benchmark_tasks()) == 1
    assert speech(await converse(hass, "say hello")) == "hello"
