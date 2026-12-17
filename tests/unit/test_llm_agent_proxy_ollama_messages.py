"""Message list LLMAgentProxy sends on the direct Ollama path."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from homeassistant.components.conversation import ConversationInput
from homeassistant.core import Context

from custom_components.neuralbridge.const import (
    AGENT_TYPE_OLLAMA,
    CONF_AGENT_TYPE,
    CONF_OLLAMA_MODEL,
    CONF_OLLAMA_URL,
)
from custom_components.neuralbridge.llm_agent_proxy import LLMAgentProxy
from custom_components.neuralbridge.ollama_client import OllamaResponse

_AGENT: dict[str, Any] = {
    "id": "ollama-1",
    CONF_AGENT_TYPE: AGENT_TYPE_OLLAMA,
    CONF_OLLAMA_URL: "http://ollama.invalid:11434",
    CONF_OLLAMA_MODEL: "llama3",
}


def _input() -> ConversationInput:
    return ConversationInput(
        text="Hello",
        context=Context(),
        conversation_id="conv-1",
        device_id=None,
        language="en",
        satellite_id=None,
        agent_id=None,
    )


async def _sent_messages(system_prompt: str) -> list[dict[str, str]]:
    """Run _process_ollama with the given system prompt; return what reached chat()."""
    client = MagicMock()
    client.chat = AsyncMock(return_value=OllamaResponse(content="Hi there"))
    session_memory = MagicMock()
    session_memory.get_messages.return_value = [{"role": "user", "content": "earlier"}]
    proxy = LLMAgentProxy(
        hass=MagicMock(),
        config_getter=MagicMock(return_value={}),
        entity_context_cache=MagicMock(),
        session_memory=session_memory,
        preference_memory=None,
        ollama_clients={"ollama-1": client},
        benchmarker_getter=MagicMock(return_value=None),
    )
    with (
        patch.object(
            proxy._prompt_builder, "build_system_prompt", return_value=(system_prompt, False)
        ),
        patch.object(proxy._prompt_builder, "build_user_text", return_value="Hello"),
    ):
        result = await proxy._process_ollama(_AGENT, _input())
    assert result is not None
    session_memory.add_turn.assert_called_once_with("conv-1", "Hello", "Hi there")
    sent: list[dict[str, str]] = client.chat.call_args.args[0]
    return sent


async def test_empty_system_prompt_sends_no_system_message() -> None:
    """With no system prompt, the request starts with history, not an empty system turn."""
    assert await _sent_messages("") == [
        {"role": "user", "content": "earlier"},
        {"role": "user", "content": "Hello"},
    ]


async def test_system_prompt_leads_the_message_list() -> None:
    """A non-empty system prompt is sent first, before history and the user turn."""
    assert await _sent_messages("Be concise.") == [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "earlier"},
        {"role": "user", "content": "Hello"},
    ]
