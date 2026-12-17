"""HA conversation error responses must count as failures, never as answers.

HA's ``agent_manager.async_converse`` turns a ``HomeAssistantError`` raised by a
conversation agent into an error ``IntentResponse`` whose speech is the error text.
Every place NeuralBridge consumes a ``conversation.process`` reply must fail over on it.
"""

from __future__ import annotations

import logging
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from homeassistant.components.conversation import ConversationInput, ConversationResult
from homeassistant.core import Context
from homeassistant.helpers import intent

from custom_components.neuralbridge.agent_backend import (
    IntegratedAgentBackend,
    LocalHAAgentBackend,
)
from custom_components.neuralbridge.const import (
    AGENT_TYPE_INTEGRATED,
    AGENT_TYPE_LOCAL_HA,
    CONF_AGENT_ASSIST_MODE,
    CONF_AGENT_NAME,
    CONF_AGENT_TYPE,
    CONF_ENTITY_ID,
)
from custom_components.neuralbridge.conversation_response import (
    is_error_response,
    response_speech,
    usable_response_section,
)
from custom_components.neuralbridge.llm_agent_proxy import LLMAgentProxy
from custom_components.neuralbridge.router_backends.integrated_router_backend import (
    IntegratedRouterBackend,
)

ENTITY = "conversation.ollama"
ERROR_TEXT = "Sorry, I had a problem talking to the server"


def _reply(speech: str, response_type: str = "query_answer") -> dict[str, Any]:
    """Return a ``conversation.process`` service response."""
    return {
        "response": {
            "response_type": response_type,
            "speech": {"plain": {"speech": speech}},
            "data": {"targets": []},
        },
        "conversation_id": "conv-1",
    }


ERROR_REPLY = _reply(ERROR_TEXT, "error")


def _input() -> ConversationInput:
    """Return a minimal ConversationInput."""
    return ConversationInput(
        text="what is the meaning of life",
        context=Context(),
        conversation_id="conv-1",
        device_id=None,
        language="en",
        satellite_id=None,
        agent_id=None,
    )


def _hass(reply: Any) -> MagicMock:
    """Return a mock hass whose conversation.process call returns *reply*."""
    hass = MagicMock()
    hass.config.language = "en"
    hass.states.get.return_value = MagicMock()
    hass.services.async_call = AsyncMock(return_value=reply)
    return hass


def _intent_response(error: bool) -> intent.IntentResponse:
    """Return an IntentResponse, optionally set to an error."""
    response = intent.IntentResponse(language="en")
    if error:
        response.async_set_error(intent.IntentResponseErrorCode.UNKNOWN, ERROR_TEXT)
    else:
        response.async_set_speech("fine")
    return response


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (ERROR_REPLY, True),
        (_reply("ok"), False),
        (_reply("done", "action_done"), False),
        ({"response": "not a dict"}, False),
        ({}, False),
        (None, False),
        ("garbage", False),
        (_intent_response(error=True), True),
        (_intent_response(error=False), False),
        (ConversationResult(response=_intent_response(error=True)), True),
        (ConversationResult(response=_intent_response(error=False)), False),
    ],
)
def test_is_error_response(response: Any, expected: bool) -> None:
    """Error responses are recognised in dict and object form; anything else is not one."""
    assert is_error_response(response) is expected


@pytest.mark.parametrize("response", [{}, [], "x", {"response": None}, {"response": "x"}])
def test_usable_response_section_malformed(response: Any, caplog: pytest.LogCaptureFixture) -> None:
    """A malformed reply has no usable section and is logged as an unexpected shape."""
    assert usable_response_section(response, ENTITY) is None
    assert [r.levelno for r in caplog.records] == [logging.ERROR]
    assert "unexpected response shape" in caplog.text


def test_usable_response_section_none_not_logged(caplog: pytest.LogCaptureFixture) -> None:
    """A None reply (the call raised and was logged already) is not logged again."""
    with caplog.at_level(logging.DEBUG):
        assert usable_response_section(None, ENTITY) is None
    assert not caplog.records


def test_usable_response_section_error_logs_without_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An error reply is unusable and logged at WARNING without the error text."""
    with caplog.at_level(logging.DEBUG):
        assert usable_response_section(ERROR_REPLY, ENTITY) is None
    assert [r.levelno for r in caplog.records] == [logging.WARNING]
    assert ENTITY in caplog.text
    assert ERROR_TEXT not in caplog.text


def test_usable_response_section_error_custom_level(caplog: pytest.LogCaptureFixture) -> None:
    """The caller chooses the log level for an error reply."""
    with caplog.at_level(logging.DEBUG):
        assert usable_response_section(ERROR_REPLY, ENTITY, logging.DEBUG) is None
    assert [r.levelno for r in caplog.records] == [logging.DEBUG]


def test_usable_response_section_normal() -> None:
    """A normal reply returns its section unchanged."""
    reply = _reply("ok")
    assert usable_response_section(reply, ENTITY) is reply["response"]


@pytest.mark.parametrize(
    ("section", "expected"),
    [
        ({"speech": {"plain": {"speech": "hi"}}}, "hi"),
        ({"speech": {"plain": {"speech": ""}}}, ""),
        ({"speech": {"plain": {}}}, ""),
        ({"speech": {"plain": "x"}}, ""),
        ({"speech": "x"}, ""),
        ({}, ""),
    ],
)
def test_response_speech(section: dict[str, Any], expected: str) -> None:
    """Speech is extracted when present; malformed nesting yields an empty string."""
    assert response_speech(section) == expected


# ---------------------------------------------------------------------------
# Agent backends (INTEGRATED and LOCAL_HA)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("reply", "expected"),
    [(ERROR_REPLY, None), (_reply("the answer"), "the answer"), ({"response": 1}, None)],
)
async def test_integrated_backend(reply: Any, expected: str | None) -> None:
    """IntegratedAgentBackend fails on an error or malformed reply; normal replies pass."""
    config = {CONF_ENTITY_ID: ENTITY}
    backend = IntegratedAgentBackend(_hass(reply), config)
    result = await backend.process(_input(), config, timeout=5)
    if expected is None:
        assert result is None
    else:
        assert result is not None
        assert result.response.speech["plain"]["speech"] == expected


@pytest.mark.parametrize("assist_mode", [True, False])
async def test_local_ha_backend_error_is_failure(
    assist_mode: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """LOCAL_HA never accepts an error reply, whatever assist_mode says; it logs quietly."""
    config = {CONF_AGENT_ASSIST_MODE: assist_mode}
    backend = LocalHAAgentBackend(_hass(ERROR_REPLY), config)
    with caplog.at_level(logging.DEBUG):
        assert await backend.process(_input(), config, timeout=5) is None
    assert all(r.levelno == logging.DEBUG for r in caplog.records)


async def test_local_ha_backend_free_text_still_accepted_without_assist_mode() -> None:
    """assist_mode=False still accepts a non-error free-text reply."""
    config = {CONF_AGENT_ASSIST_MODE: False}
    backend = LocalHAAgentBackend(_hass(_reply("It is sunny")), config)
    result = await backend.process(_input(), config, timeout=5)
    assert result is not None
    assert result.response.speech["plain"]["speech"] == "It is sunny"


async def test_local_ha_backend_malformed_is_failure() -> None:
    """A malformed reply is a failure."""
    config = {CONF_AGENT_ASSIST_MODE: False}
    backend = LocalHAAgentBackend(_hass({"response": ["x"]}), config)
    assert await backend.process(_input(), config, timeout=5) is None


# ---------------------------------------------------------------------------
# llm_agent_proxy._process_integrated
# ---------------------------------------------------------------------------


def _proxy(reply: Any) -> LLMAgentProxy:
    """Return an LLMAgentProxy whose hass returns *reply* from conversation.process."""
    return LLMAgentProxy(
        hass=_hass(reply),
        config_getter=MagicMock(return_value={}),
        entity_context_cache=MagicMock(),
        session_memory=MagicMock(),
        preference_memory=None,
        ollama_clients={},
        benchmarker_getter=MagicMock(return_value=None),
    )


def _agent_config(agent_type: str, assist_mode: bool = False) -> dict[str, Any]:
    """Return an integrated / LOCAL_HA agent config."""
    return {
        CONF_AGENT_NAME: "Agent",
        CONF_AGENT_TYPE: agent_type,
        CONF_ENTITY_ID: ENTITY,
        CONF_AGENT_ASSIST_MODE: assist_mode,
    }


async def _run_proxy(reply: Any, config: dict[str, Any]) -> ConversationResult | None:
    """Run _process_integrated with prompt building stubbed out."""
    proxy = _proxy(reply)
    with patch.object(proxy._prompt_builder, "build_user_text", return_value="q"):
        return await proxy._process_integrated(config, _input())


async def test_proxy_error_reply_is_failure(caplog: pytest.LogCaptureFixture) -> None:
    """An integrated agent's error reply fails over and the text is never logged."""
    with caplog.at_level(logging.DEBUG):
        result = await _run_proxy(ERROR_REPLY, _agent_config(AGENT_TYPE_INTEGRATED))
    assert result is None
    assert "returned an error response" in caplog.text
    assert "unexpected response shape" not in caplog.text
    assert ERROR_TEXT not in caplog.text


@pytest.mark.parametrize("assist_mode", [True, False])
async def test_proxy_local_ha_error_reply_is_failure(
    assist_mode: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """LOCAL_HA error replies fail whatever assist_mode says, logged at DEBUG only."""
    with caplog.at_level(logging.DEBUG):
        result = await _run_proxy(ERROR_REPLY, _agent_config(AGENT_TYPE_LOCAL_HA, assist_mode))
    assert result is None
    assert all(r.levelno == logging.DEBUG for r in caplog.records)


@pytest.mark.parametrize("reply", [{"response": "x"}, {"other": 1}, "garbage"])
async def test_proxy_malformed_reply_is_failure(
    reply: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """A malformed reply fails and is logged as an unexpected shape."""
    result = await _run_proxy(reply, _agent_config(AGENT_TYPE_INTEGRATED))
    assert result is None
    assert "unexpected response shape" in caplog.text


async def test_proxy_normal_reply_unchanged() -> None:
    """A normal reply is still returned as the answer."""
    result = await _run_proxy(_reply("the answer"), _agent_config(AGENT_TYPE_INTEGRATED))
    assert result is not None
    assert result.response.speech["plain"]["speech"] == "the answer"


# ---------------------------------------------------------------------------
# router_backends.integrated_router_backend
# ---------------------------------------------------------------------------


async def test_router_error_reply_returns_none(caplog: pytest.LogCaptureFixture) -> None:
    """A router error reply applies the fallback, logged at WARNING without the text."""
    backend = IntegratedRouterBackend(_hass(ERROR_REPLY))
    with caplog.at_level(logging.DEBUG):
        assert await backend.call({CONF_ENTITY_ID: ENTITY}, "prompt") is None
    assert [r.levelno for r in caplog.records] == [logging.WARNING]
    assert ENTITY in caplog.text
    assert ERROR_TEXT not in caplog.text


async def test_router_normal_reply_unchanged() -> None:
    """A normal router reply is returned as speech text."""
    backend = IntegratedRouterBackend(_hass(_reply('{"local_ha": false}')))
    assert await backend.call({CONF_ENTITY_ID: ENTITY}, "prompt") == '{"local_ha": false}'


async def test_router_malformed_reply_returns_none() -> None:
    """A malformed router reply returns None."""
    backend = IntegratedRouterBackend(_hass({"response": "x"}))
    assert await backend.call({CONF_ENTITY_ID: ENTITY}, "prompt") is None
