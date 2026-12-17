"""End-to-end: a direct-HTTP AGENT_TYPE_OLLAMA agent (not the HA Ollama integration)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from custom_components.neuralbridge.languages_loader import get_string

from .agent_configs import OLLAMA_MODEL, OLLAMA_URL, ollama_agent
from .conversation_client import converse, speech

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from homeassistant.core import HomeAssistant
    from pytest_homeassistant_custom_component.test_util.aiohttp import AiohttpClientMocker

CHAT_URL = f"{OLLAMA_URL}/api/chat"


async def test_ollama_agent_answers_over_http(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    direct_http: None,
    setup_neuralbridge: Callable[..., Awaitable[Any]],
) -> None:
    """The user's text is POSTed to /api/chat and the model's reply is spoken."""
    aioclient_mock.post(
        CHAT_URL,
        json={"model": OLLAMA_MODEL, "message": {"role": "assistant", "content": "42"}},
    )
    await setup_neuralbridge([ollama_agent(1)])

    result = await converse(hass, "what is six times seven")

    assert speech(result) == "42"
    chat_calls = [c for c in aioclient_mock.mock_calls if str(c[1]) == CHAT_URL]
    assert len(chat_calls) == 1
    body = chat_calls[0][2]
    assert body["model"] == OLLAMA_MODEL
    assert body["messages"][-1]["role"] == "user"
    assert "what is six times seven" in body["messages"][-1]["content"]


async def test_ollama_http_error_falls_back(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    direct_http: None,
    setup_neuralbridge: Callable[..., Awaitable[Any]],
) -> None:
    """An HTTP 500 from Ollama is not spoken; the user hears a fallback message."""
    aioclient_mock.post(CHAT_URL, status=500, text="internal error")
    await setup_neuralbridge([ollama_agent(1)])

    result = await converse(hass, "what is six times seven")

    assert speech(result) == get_string("en", "responses", "fallback")
