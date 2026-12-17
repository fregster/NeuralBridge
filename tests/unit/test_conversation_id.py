"""Every turn runs under a real HA conversation id; nothing falls back to a shared key.

Covers NeuralBridgeAgent._async_handle_message (HA's chat session supplies the id)
and the fail-closed paths of the confirmation handlers when no id is present.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

from homeassistant.components.conversation import ConversationInput, ConversationResult
from homeassistant.core import Context, HomeAssistant
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.neuralbridge.const import (
    AGENT_TYPE_LOCAL_HA,
    CONF_AGENT_NAME,
    CONF_AGENT_TYPE,
    CONF_AGENTS,
    CONF_HIGH_STAKES_DOMAINS,
    CONF_HIGH_STAKES_ENABLED,
    DOMAIN,
    GUARD_RAIL_ACTION_NOTIFY_ASK,
)
from custom_components.neuralbridge.conversation import NeuralBridgeAgent
from custom_components.neuralbridge.languages_loader import get_string
from custom_components.neuralbridge.preference_analyser import PreferenceSuggestion
from custom_components.neuralbridge.preference_memory import PreferenceMemory

if TYPE_CHECKING:
    import pytest

_LOCAL_HA = {"id": "ha-1", CONF_AGENT_TYPE: AGENT_TYPE_LOCAL_HA, CONF_AGENT_NAME: "HA"}


def _input(text: str, conversation_id: str | None = None) -> ConversationInput:
    return ConversationInput(
        text=text,
        context=Context(),
        conversation_id=conversation_id,
        device_id=None,
        satellite_id=None,
        language="en",
        agent_id=None,
    )


def _speech(result: ConversationResult) -> str:
    return str(result.response.speech["plain"]["speech"])


def _high_stakes_agent(hass: HomeAssistant) -> NeuralBridgeAgent:
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={
            CONF_AGENTS: [_LOCAL_HA],
            CONF_HIGH_STAKES_ENABLED: True,
            CONF_HIGH_STAKES_DOMAINS: ["lock"],
        },
    )
    entry.add_to_hass(hass)
    return NeuralBridgeAgent(hass, entry)


# ── NeuralBridgeAgent._async_handle_message ───────────────────────────────────


async def test_new_conversation_is_given_an_id(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry
) -> None:
    """With no id from the caller, HA's chat session creates one and every step uses it."""
    agent = NeuralBridgeAgent(hass, mock_config_entry)
    seen: list[str | None] = []

    async def compute(user_input: ConversationInput) -> ConversationResult:
        seen.append(user_input.conversation_id)
        return agent._create_result("ok", user_input.conversation_id)

    with patch.object(agent._pipeline, "_compute_result", side_effect=compute):
        result = await agent.async_process(_input("hello"))

    assert result.conversation_id
    assert seen == [result.conversation_id]


async def test_follow_up_turn_keeps_the_returned_id(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry
) -> None:
    """Sending the returned id back continues the same conversation."""
    agent = NeuralBridgeAgent(hass, mock_config_entry)

    first = await agent.async_process(_input("hello"))
    second = await agent.async_process(_input("again", first.conversation_id))

    assert first.conversation_id
    assert second.conversation_id == first.conversation_id


async def test_two_new_conversations_get_different_ids(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry
) -> None:
    """Two callers without ids never share one conversation."""
    agent = NeuralBridgeAgent(hass, mock_config_entry)

    first = await agent.async_process(_input("hello"))
    second = await agent.async_process(_input("hello"))

    assert first.conversation_id != second.conversation_id


async def test_result_without_id_is_stamped_with_the_conversation_id(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry
) -> None:
    """A result built without an id (any path) still carries the conversation's id."""
    agent = NeuralBridgeAgent(hass, mock_config_entry)
    bare = agent._create_result("ok", None)

    with patch.object(agent._pipeline, "_compute_result", AsyncMock(return_value=bare)):
        result = await agent.async_process(_input("hello", "session-7"))

    assert result.conversation_id == "session-7"


async def test_debug_log_has_char_count_not_user_text(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry, caplog: pytest.LogCaptureFixture
) -> None:
    """NeuralBridge logs the length of the user's text, never the text (PII)."""
    agent = NeuralBridgeAgent(hass, mock_config_entry)
    user_text = "This is a private message"

    with caplog.at_level(logging.DEBUG, logger="custom_components.neuralbridge"):
        await agent.async_process(_input(user_text))

    ours = " ".join(
        r.getMessage() for r in caplog.records if r.name.startswith("custom_components")
    )
    assert user_text not in ours
    assert f"{len(user_text)} chars" in ours


# ── Confirmations are per conversation ────────────────────────────────────────


async def test_confirmation_check_without_id_resolves_nothing(
    hass: HomeAssistant,
) -> None:
    """No id means no pending action can be confirmed, whatever the caches hold."""
    agent = _high_stakes_agent(hass)
    pending = agent._create_result("unlocked", "conv-a")
    await agent._high_stakes_cache.store_pending("conv-a", pending, ["lock.front"])

    assert await agent._handle_confirmation_check(_input("yes")) is None
    assert await agent._high_stakes_cache.get_pending("conv-a") is not None


async def test_high_stakes_pending_cannot_be_confirmed_from_another_conversation(
    hass: HomeAssistant,
) -> None:
    """Conversation B saying "yes" does not confirm conversation A's pending action."""
    agent = _high_stakes_agent(hass)
    pending = agent._create_result("unlocked", "conv-a")
    await agent._high_stakes_cache.store_pending("conv-a", pending, ["lock.front"])

    assert await agent._handle_confirmation_check(_input("yes", "conv-b")) is None
    confirmed = await agent._handle_confirmation_check(_input("yes", "conv-a"))

    assert confirmed is pending
    assert await agent._high_stakes_cache.get_pending("conv-a") is None


async def test_guard_rail_pending_cannot_be_confirmed_from_another_conversation(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry
) -> None:
    """A notify-ask answer held for A is not released by "yes" in B."""
    agent = NeuralBridgeAgent(hass, mock_config_entry)
    await agent._guard_rail_cache.store_pending_response("conv-a", "held answer", None)

    assert await agent._handle_confirmation_check(_input("yes", "conv-b")) is None
    released = await agent._handle_confirmation_check(_input("yes", "conv-a"))

    assert released is not None
    assert _speech(released) == "held answer"
    assert released.conversation_id == "conv-a"


async def test_resolve_high_stakes_without_id_returns_none(hass: HomeAssistant) -> None:
    """The resolver refuses to act when the turn has no conversation id."""
    agent = _high_stakes_agent(hass)
    pending = (agent._create_result("unlocked", None), ["lock.front"])

    assert await agent._resolve_high_stakes_confirmation(_input("yes"), pending) is None


async def test_check_high_stakes_without_id_withholds_the_result(hass: HomeAssistant) -> None:
    """With nowhere to hold a pending action, the result is replaced by a cancellation."""
    agent = _high_stakes_agent(hass)
    result = agent._create_result("unlocked the door", None)

    ret = await agent._check_high_stakes(_LOCAL_HA, result, _input("unlock the door"))

    assert ret is not None
    assert _speech(ret) == get_string("en", "responses", "high_stakes_cancelled")
    assert agent._high_stakes_cache._cache == {}


async def test_check_high_stakes_stores_pending_under_the_conversation(
    hass: HomeAssistant,
) -> None:
    """A matched high-stakes target is held under the turn's own conversation id."""
    agent = _high_stakes_agent(hass)
    agent._llm_proxy._local_ha_targets["conv-a"] = ["lock.front"]
    result = agent._create_result("unlocked the door", "conv-a")

    ret = await agent._check_high_stakes(_LOCAL_HA, result, _input("unlock", "conv-a"))

    assert ret is not None
    assert ret.conversation_id == "conv-a"
    assert await agent._high_stakes_cache.get_pending("conv-a") is not None


# ── Guard-rail notify-ask ─────────────────────────────────────────────────────


async def test_notify_ask_without_id_blocks(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry
) -> None:
    """notify_ask cannot hold an answer without a conversation, so it blocks."""
    agent = NeuralBridgeAgent(hass, mock_config_entry)
    result = agent._create_result("risky", None)

    ret = await agent._apply_guard_rail_action(
        GUARD_RAIL_ACTION_NOTIFY_ASK, result, "risky", None, None
    )

    assert ret is not None
    assert _speech(ret) == get_string("en", "responses", "guard_rail_blocked")
    assert agent._guard_rail_cache._cache == {}


async def test_notify_ask_holds_answer_under_the_conversation(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry
) -> None:
    """notify_ask holds the answer under the turn's conversation id."""
    agent = NeuralBridgeAgent(hass, mock_config_entry)
    result = agent._create_result("risky", "conv-a")

    ret = await agent._apply_guard_rail_action(
        GUARD_RAIL_ACTION_NOTIFY_ASK, result, "risky", "conv-a", None
    )

    assert ret is not None
    assert ret.conversation_id == "conv-a"
    assert await agent._guard_rail_cache.get_pending_response("conv-a") == ("risky", None)


# ── Preference suggestions ────────────────────────────────────────────────────


def _with_preferences(agent: NeuralBridgeAgent) -> AsyncMock:
    memory = AsyncMock(spec=PreferenceMemory)
    memory.is_suggestion_cooling_down.return_value = False
    agent._preference_memory = memory
    return memory


async def test_preference_confirmation_without_id_returns_none(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry
) -> None:
    """A bare "yes" without a conversation confirms no preference."""
    agent = NeuralBridgeAgent(hass, mock_config_entry)
    memory = _with_preferences(agent)

    assert await agent._resolve_preference_confirmation(_input("yes")) is None
    memory.confirm.assert_not_awaited()


async def test_soft_suggestion_without_id_is_not_asked(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry
) -> None:
    """Without a conversation the answer could not be matched, so no question is asked."""
    agent = NeuralBridgeAgent(hass, mock_config_entry)
    _with_preferences(agent)
    result = agent._create_result("In the news today...", None)

    returned = await agent._analyse_and_suggest(_input("Get me the news from BBC"), result)

    assert returned is result
    assert agent._pending_preference_suggestions == {}


async def test_soft_suggestion_is_held_under_the_conversation(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry
) -> None:
    """A soft suggestion waits for an answer in its own conversation only."""
    agent = NeuralBridgeAgent(hass, mock_config_entry)
    _with_preferences(agent)
    result = agent._create_result("In the news today...", "conv-a")

    returned = await agent._analyse_and_suggest(
        _input("Get me the news from BBC", "conv-a"), result
    )

    assert returned.conversation_id == "conv-a"
    assert isinstance(agent._pending_preference_suggestions["conv-a"], PreferenceSuggestion)
    assert await agent._resolve_preference_confirmation(_input("yes", "conv-b")) is None
