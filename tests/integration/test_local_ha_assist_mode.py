"""End-to-end: a LOCAL_HA agent with assist_mode=True only keeps device-control answers.

The LOCAL_HA agent talks to HA's real built-in intent engine
(``conversation.home_assistant``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pytest_homeassistant_custom_component.common import async_mock_service

from .agent_configs import integrated_agent, local_ha_agent
from .conversation_client import converse, speech

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from homeassistant.core import HomeAssistant

LLM = "conversation.general_llm"


async def test_non_action_response_falls_through_to_llm(
    hass: HomeAssistant,
    add_fake_llms: Callable[..., Awaitable[Any]],
    setup_neuralbridge: Callable[..., Awaitable[Any]],
) -> None:
    """A question the intent engine cannot match is answered by the next agent.

    Avoid trivia-style questions here: HA 2026.3's fuzzy matcher maps "what is the capital of
    France" to the current-time intent.
    """
    llms = await add_fake_llms("general_llm")
    llms[LLM].reply = "Plants make food from light."
    await setup_neuralbridge([local_ha_agent(1, assist_mode=True), integrated_agent(LLM, 2)])

    result = await converse(hass, "explain photosynthesis to a child")

    assert speech(result) == "Plants make food from light."
    assert len(llms[LLM].received) == 1


async def test_action_done_response_is_kept(
    hass: HomeAssistant,
    add_fake_llms: Callable[..., Awaitable[Any]],
    setup_neuralbridge: Callable[..., Awaitable[Any]],
) -> None:
    """A device command handled by the intent engine is answered without the LLM."""
    hass.states.async_set("light.kitchen", "off", {"friendly_name": "Kitchen"})
    turn_on_calls = async_mock_service(hass, "light", "turn_on")
    llms = await add_fake_llms("general_llm")
    await setup_neuralbridge([local_ha_agent(1, assist_mode=True), integrated_agent(LLM, 2)])

    result = await converse(hass, "turn on the kitchen")

    assert speech(result)
    assert [call.data["entity_id"] for call in turn_on_calls] == [["light.kitchen"]]
    assert llms[LLM].received == []
