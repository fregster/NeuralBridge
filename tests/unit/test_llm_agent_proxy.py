"""Tests for LLMAgentProxy — focused on delegation and proxy methods."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from homeassistant.components.conversation import ConversationInput
from homeassistant.core import Context

from custom_components.neuralbridge.const import (
    AGENT_TYPE_INTEGRATED,
    CONF_AGENT_TYPE,
    CONF_ENTITY_ID,
)
from custom_components.neuralbridge.llm_agent_proxy import LLMAgentProxy


def _make_proxy() -> LLMAgentProxy:
    """Create an LLMAgentProxy with all dependencies mocked."""
    hass = MagicMock()
    return LLMAgentProxy(
        hass=hass,
        config_getter=MagicMock(return_value={}),
        entity_context_cache=MagicMock(),
        session_memory=MagicMock(),
        preference_memory=None,
        ollama_clients={},
        benchmarker_getter=MagicMock(return_value=None),
    )


class TestRenderHaContext:
    """Tests for LLMAgentProxy._render_ha_context."""

    def test_render_ha_context_delegates_to_prompt_builder(self) -> None:
        """_render_ha_context proxies through to PromptBuilder.render_ha_context."""
        proxy = _make_proxy()
        expected = "rendered HA context prompt"

        with patch.object(
            proxy._prompt_builder,
            "render_ha_context",
            return_value=expected,
        ) as mock_render:
            result = proxy._render_ha_context("raw prompt text")

        mock_render.assert_called_once_with("raw prompt text")
        assert result == expected

    def test_render_ha_context_passes_prompt_unchanged(self) -> None:
        """The prompt string is passed as-is to PromptBuilder.render_ha_context."""
        proxy = _make_proxy()
        prompt = "  some prompt with spaces  "

        with patch.object(
            proxy._prompt_builder,
            "render_ha_context",
            return_value=prompt,
        ):
            result = proxy._render_ha_context(prompt)

        assert result == prompt


class TestProcessIntegratedPayload:
    """conversation.process payload built by LLMAgentProxy._process_integrated."""

    @staticmethod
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

    async def _call(self, conversation_id: str | None) -> dict[str, Any]:
        proxy = _make_proxy()
        async_call = AsyncMock(
            return_value={"response": {"speech": {"plain": {"speech": "Hello!"}}}}
        )
        proxy._hass.services.async_call = async_call
        agent_config = {CONF_AGENT_TYPE: AGENT_TYPE_INTEGRATED, CONF_ENTITY_ID: "conversation.llm"}
        with patch.object(proxy._prompt_builder, "build_user_text", return_value="query"):
            result = await proxy._process_integrated(agent_config, self._input(conversation_id))
        assert result is not None
        return dict(async_call.call_args.args[2])

    async def test_never_forwards_neuralbridge_conversation_id(self) -> None:
        """NeuralBridge's own id is not sent: each sub-agent keeps its own HA session."""
        data = await self._call("conv-1")
        assert "conversation_id" not in data

    async def test_omits_conversation_id_when_none(self) -> None:
        """None is never sent: HA's conversation.process schema rejects it."""
        data = await self._call(None)
        assert data == {"text": "query", "agent_id": "conversation.llm", "language": "en"}
