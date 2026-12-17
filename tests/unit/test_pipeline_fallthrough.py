"""Pipeline fall-through: an announce hint with nothing to say, and re-route preambles."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, patch

from homeassistant.components.conversation import ConversationInput
from homeassistant.core import Context
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.neuralbridge.const import (
    AGENT_TYPE_LOCAL_HA,
    AGENT_TYPE_OLLAMA,
    AGENT_TYPE_WEB_SEARCH,
    CANNOT_ANSWER_SENTINEL,
    CONF_AGENT_CACHE_ENABLED,
    CONF_AGENT_ENABLED,
    CONF_AGENT_NAME,
    CONF_AGENT_TYPE,
    CONF_AGENTS,
    CONF_ANNOUNCE_MEDIA_PLAYERS,
    CONF_IS_ROUTER,
    CONF_PRIORITY,
    CONF_TIMEOUT,
    DOMAIN,
)
from custom_components.neuralbridge.conversation import NeuralBridgeAgent
from custom_components.neuralbridge.languages_loader import get_string
from custom_components.neuralbridge.router_decision import RouterDecision

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant


def _input(text: str) -> ConversationInput:
    return ConversationInput(
        text=text,
        context=Context(),
        conversation_id=None,
        device_id=None,
        language="en",
        satellite_id=None,
        agent_id=None,
    )


def _agent_cfg(agent_id: str, agent_type: str, priority: int, **extra: Any) -> dict[str, Any]:
    return {
        "id": agent_id,
        CONF_AGENT_TYPE: agent_type,
        CONF_AGENT_ENABLED: True,
        CONF_AGENT_NAME: agent_id,
        CONF_PRIORITY: priority,
        CONF_TIMEOUT: 5,
        CONF_AGENT_CACHE_ENABLED: False,
        **extra,
    }


async def test_announce_hint_without_message_falls_through_to_agents(
    hass: HomeAssistant,
) -> None:
    """A bare trigger word has nothing to broadcast, so the processing agents answer."""
    router = _agent_cfg("router", AGENT_TYPE_OLLAMA, 99, **{CONF_IS_ROUTER: True})
    local = _agent_cfg("ha", AGENT_TYPE_LOCAL_HA, 10)
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={CONF_AGENTS: [router, local], CONF_ANNOUNCE_MEDIA_PLAYERS: ["media_player.k"]},
    )
    entry.add_to_hass(hass)
    agent = NeuralBridgeAgent(hass, entry)
    answer = agent._create_result("What should I announce?")
    hint = RouterDecision(local_ha=False, complexity=10, intent_hint="announce")

    with (
        patch.object(agent, "_check_with_routers", new_callable=AsyncMock, return_value=hint),
        patch.object(agent, "_send_broadcast_announcement", new_callable=AsyncMock) as bcast,
        patch.object(
            agent, "_try_processing_agents", new_callable=AsyncMock, return_value=answer
        ) as processing,
    ):
        result = await agent._compute_result(_input("announce"))

    bcast.assert_not_awaited()
    processing.assert_awaited_once()
    assert result is answer


async def _rerouted_answer(hass: HomeAssistant, second_type: str) -> str:
    entry = MockConfigEntry(domain=DOMAIN, data={CONF_AGENTS: []})
    agent = NeuralBridgeAgent(hass, entry)
    first = _agent_cfg("a", AGENT_TYPE_OLLAMA, 10)
    second = _agent_cfg("b", second_type, 20)
    replies = iter(
        [agent._create_result(CANNOT_ANSWER_SENTINEL), agent._create_result("The answer.")]
    )

    async def _tracking(*_args: Any, **_kwargs: Any) -> Any:
        return next(replies)

    with patch.object(agent, "_try_agent_with_tracking", side_effect=_tracking):
        result = await agent._try_processing_agents([first, second], _input("q"))
    return agent._extract_response_text(result)


async def test_reroute_to_general_agent_is_prefixed_with_preamble(hass: HomeAssistant) -> None:
    preamble = get_string("en_gb", "responses", "reroute_agent")
    assert preamble
    assert await _rerouted_answer(hass, AGENT_TYPE_OLLAMA) == preamble + "The answer."


async def test_reroute_to_web_search_is_prefixed_with_web_preamble(hass: HomeAssistant) -> None:
    preamble = get_string("en_gb", "responses", "reroute_web_search")
    assert preamble
    assert await _rerouted_answer(hass, AGENT_TYPE_WEB_SEARCH) == preamble + "The answer."
