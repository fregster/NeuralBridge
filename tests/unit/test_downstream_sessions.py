"""Tests for DownstreamSessions and its use by LLMAgentProxy._process_integrated."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from homeassistant.components.conversation import ConversationInput
from homeassistant.core import Context

from custom_components.neuralbridge.const import (
    AGENT_TYPE_INTEGRATED,
    CONF_AGENT_TYPE,
    CONF_ENTITY_ID,
)
from custom_components.neuralbridge.downstream_sessions import DownstreamSessions
from custom_components.neuralbridge.llm_agent_proxy import LLMAgentProxy

LLM = "conversation.llm"
OTHER = "conversation.other"


# ── DownstreamSessions ────────────────────────────────────────────────────────


def test_unknown_conversation_has_no_downstream_id() -> None:
    """A conversation never seen starts a fresh downstream session."""
    sessions = DownstreamSessions()
    assert sessions.get("conv-a", LLM) is None


@pytest.mark.parametrize("conversation_id", [None, ""])
def test_missing_conversation_id_is_never_mapped(conversation_id: str | None) -> None:
    """Without NeuralBridge's own id nothing is stored or returned (no shared slot)."""
    sessions = DownstreamSessions()
    sessions.remember(conversation_id, LLM, {"conversation_id": "down-1"})
    assert sessions.get(conversation_id, LLM) is None
    assert sessions._ids == {}


def test_remembered_id_is_per_conversation_and_per_agent() -> None:
    """Each (conversation, agent) pair gets back only its own downstream id."""
    sessions = DownstreamSessions()
    sessions.remember("conv-a", LLM, {"conversation_id": "down-1"})

    assert sessions.get("conv-a", LLM) == "down-1"
    assert sessions.get("conv-a", OTHER) is None
    assert sessions.get("conv-b", LLM) is None


def test_newer_downstream_id_replaces_older() -> None:
    """When HA starts a new session for an expired id, the new id is kept."""
    sessions = DownstreamSessions()
    sessions.remember("conv-a", LLM, {"conversation_id": "down-1"})
    sessions.remember("conv-a", LLM, {"conversation_id": "down-2"})
    assert sessions.get("conv-a", LLM) == "down-2"


@pytest.mark.parametrize(
    "response",
    [
        None,
        "not a dict",
        {},
        {"conversation_id": None},
        {"conversation_id": 42},
        {"conversation_id": ""},
        {"conversation_id": "x" * 257},
    ],
)
def test_untrusted_response_ids_are_ignored(response: Any) -> None:
    """Only a non-empty, bounded string from the agent's reply is stored."""
    sessions = DownstreamSessions()
    sessions.remember("conv-a", LLM, response)
    assert sessions.get("conv-a", LLM) is None


def test_least_recently_used_conversation_is_dropped() -> None:
    """The map is bounded; a conversation read recently survives eviction."""
    sessions = DownstreamSessions(max_conversations=2)
    sessions.remember("conv-a", LLM, {"conversation_id": "down-a"})
    sessions.remember("conv-b", LLM, {"conversation_id": "down-b"})
    assert sessions.get("conv-a", LLM) == "down-a"  # conv-a is now most recent

    sessions.remember("conv-c", LLM, {"conversation_id": "down-c"})

    assert sessions.get("conv-b", LLM) is None
    assert sessions.get("conv-a", LLM) == "down-a"
    assert sessions.get("conv-c", LLM) == "down-c"


# ── LLMAgentProxy._process_integrated ─────────────────────────────────────────


def _input(conversation_id: str | None) -> ConversationInput:
    return ConversationInput(
        text="Hi",
        context=Context(),
        conversation_id=conversation_id,
        device_id=None,
        language="en",
        satellite_id=None,
        agent_id=None,
    )


def _proxy(reply: dict[str, Any] | Exception) -> tuple[LLMAgentProxy, AsyncMock]:
    proxy = LLMAgentProxy(
        hass=MagicMock(),
        config_getter=MagicMock(return_value={}),
        entity_context_cache=MagicMock(),
        session_memory=MagicMock(),
        preference_memory=None,
        ollama_clients={},
        benchmarker_getter=MagicMock(return_value=None),
    )
    if isinstance(reply, Exception):
        async_call = AsyncMock(side_effect=reply)
    else:
        async_call = AsyncMock(return_value=reply)
    proxy._hass.services.async_call = async_call
    return proxy, async_call


async def _turn(proxy: LLMAgentProxy, conversation_id: str | None, entity_id: str = LLM) -> Any:
    config = {CONF_AGENT_TYPE: AGENT_TYPE_INTEGRATED, CONF_ENTITY_ID: entity_id}
    with patch.object(proxy._prompt_builder, "build_user_text", return_value="query"):
        return await proxy._process_integrated(config, _input(conversation_id))


def _sent_id(async_call: AsyncMock) -> str | None:
    data: dict[str, Any] = async_call.call_args.args[2]
    return data.get("conversation_id")


async def test_follow_up_sends_the_agents_own_id_not_neuralbridges() -> None:
    """Turn 1 sends no id; turn 2 sends the id the agent returned, never NeuralBridge's."""
    reply = {"response": {"speech": {"plain": {"speech": "Hi!"}}}, "conversation_id": "down-1"}
    proxy, async_call = _proxy(reply)

    first = await _turn(proxy, "nb-conv")
    assert _sent_id(async_call) is None
    second = await _turn(proxy, "nb-conv")

    assert _sent_id(async_call) == "down-1"
    assert first.conversation_id == second.conversation_id == "nb-conv"


async def test_other_conversation_and_other_agent_start_fresh_sessions() -> None:
    """The downstream id is not reused for a different conversation or agent."""
    reply = {"response": {"speech": {"plain": {"speech": "Hi!"}}}, "conversation_id": "down-1"}
    proxy, async_call = _proxy(reply)

    await _turn(proxy, "nb-conv")
    await _turn(proxy, "nb-other")
    assert _sent_id(async_call) is None
    await _turn(proxy, "nb-conv", OTHER)
    assert _sent_id(async_call) is None


async def test_failed_call_stores_no_downstream_id() -> None:
    """An exception from the agent leaves no mapping behind."""
    proxy, _ = _proxy(RuntimeError("boom"))

    assert await _turn(proxy, "nb-conv") is None
    assert proxy._downstream_sessions.get("nb-conv", LLM) is None


async def test_targets_are_kept_per_conversation_only() -> None:
    """High-stakes targets are stored under the real id and never under a shared key."""
    reply = {
        "response": {
            "speech": {"plain": {"speech": "Unlocked"}},
            "data": {"success": [{"type": "entity", "id": "lock.front"}]},
        }
    }
    proxy, _ = _proxy(reply)

    await _turn(proxy, None)
    assert proxy._local_ha_targets == {}
    await _turn(proxy, "nb-conv")
    assert proxy.consume_local_ha_targets("nb-conv") == ["lock.front"]
