"""End-to-end: each RouterDecision branch from an integrated router picks the right agent type."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from pytest_homeassistant_custom_component.common import async_mock_service

from .agent_configs import (
    BRAVE_SEARCH_URL,
    integrated_agent,
    local_ha_agent,
    router_agent,
    web_search_agent,
)
from .conversation_client import converse, speech

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from homeassistant.core import HomeAssistant
    from pytest_homeassistant_custom_component.test_util.aiohttp import AiohttpClientMocker

ROUTER = "conversation.router_llm"
GENERAL = "conversation.general_llm"


def _decision(*, local_ha: bool = False, web_search: bool = False) -> str:
    """Return router JSON as an LLM router would emit it."""
    return json.dumps({"local_ha": local_ha, "complexity": 40, "web_search": web_search})


async def test_web_search_decision_promotes_web_search_agent(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    direct_http: None,
    add_fake_llms: Callable[..., Awaitable[Any]],
    setup_neuralbridge: Callable[..., Awaitable[Any]],
) -> None:
    """web_search=true moves the web search agent ahead of a higher-priority LLM."""
    aioclient_mock.get(
        BRAVE_SEARCH_URL,
        json={"web": {"results": [{"title": "Score", "url": "https://x", "description": "2-1"}]}},
    )
    llms = await add_fake_llms("router_llm", "general_llm")
    llms[ROUTER].reply = _decision(web_search=True)
    await setup_neuralbridge(
        [router_agent(ROUTER), integrated_agent(GENERAL, 1, "General"), web_search_agent(2)]
    )

    result = await converse(hass, "what was the football score last night")

    assert "2-1" in speech(result)
    assert llms[GENERAL].received == []


async def test_local_ha_decision_promotes_local_ha_agent(
    hass: HomeAssistant,
    add_fake_llms: Callable[..., Awaitable[Any]],
    setup_neuralbridge: Callable[..., Awaitable[Any]],
) -> None:
    """local_ha=true moves the HA intent engine ahead of a higher-priority LLM."""
    hass.states.async_set("light.kitchen", "off", {"friendly_name": "Kitchen"})
    turn_on_calls = async_mock_service(hass, "light", "turn_on")
    llms = await add_fake_llms("router_llm", "general_llm")
    llms[ROUTER].reply = _decision(local_ha=True)
    await setup_neuralbridge(
        [router_agent(ROUTER), integrated_agent(GENERAL, 1, "General"), local_ha_agent(2)]
    )

    await converse(hass, "turn on the kitchen")

    assert len(turn_on_calls) == 1
    assert llms[GENERAL].received == []


async def test_general_decision_skips_local_ha_and_web_search(
    hass: HomeAssistant,
    add_fake_llms: Callable[..., Awaitable[Any]],
    setup_neuralbridge: Callable[..., Awaitable[Any]],
) -> None:
    """local_ha=false and web_search=false send the request to the general LLM only."""
    llms = await add_fake_llms("router_llm", "general_llm")
    llms[ROUTER].reply = _decision()
    llms[GENERAL].reply = "general answer"
    await setup_neuralbridge(
        [router_agent(ROUTER), local_ha_agent(1), integrated_agent(GENERAL, 2, "General")]
    )

    result = await converse(hass, "tell me a joke")

    assert speech(result) == "general answer"


async def test_unparseable_router_reply_applies_fallback(
    hass: HomeAssistant,
    add_fake_llms: Callable[..., Awaitable[Any]],
    setup_neuralbridge: Callable[..., Awaitable[Any]],
) -> None:
    """A router reply that is not JSON falls back to the default decision; the LLM answers."""
    llms = await add_fake_llms("router_llm", "general_llm")
    llms[ROUTER].reply = "Sure! I think this is a general question."
    llms[GENERAL].reply = "general answer"
    await setup_neuralbridge([router_agent(ROUTER), integrated_agent(GENERAL, 1, "General")])

    result = await converse(hass, "tell me a joke")

    assert speech(result) == "general answer"
    assert len(llms[ROUTER].received) == 1
