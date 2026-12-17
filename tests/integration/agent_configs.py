"""Builders for NeuralBridge agent dicts, shaped as config_flow.py stores them."""

from __future__ import annotations

import uuid
from typing import Any

from custom_components.neuralbridge.const import (
    AGENT_TYPE_INTEGRATED,
    AGENT_TYPE_LOCAL_HA,
    AGENT_TYPE_OLLAMA,
    AGENT_TYPE_WEB_SEARCH,
    CONF_AGENT_ASSIST_MODE,
    CONF_AGENT_ENABLED,
    CONF_AGENT_NAME,
    CONF_AGENT_TYPE,
    CONF_ENTITY_ID,
    CONF_IS_ROUTER,
    CONF_OLLAMA_MODEL,
    CONF_OLLAMA_URL,
    CONF_PRIORITY,
    CONF_SEARCH_API_KEY,
    CONF_SEARCH_PROVIDER,
    CONF_TIMEOUT,
    PRIORITY_ROUTER,
    SEARCH_PROVIDER_BRAVE,
)

OLLAMA_URL = "http://ollama.test:11434"
OLLAMA_MODEL = "llama3.2"
BRAVE_SEARCH_URL = "https://api.search.brave.com/res/v1/web/search"


def _base(agent_type: str, name: str, priority: int) -> dict[str, Any]:
    """Return the keys every agent dict carries."""
    return {
        "id": str(uuid.uuid4()),
        CONF_AGENT_TYPE: agent_type,
        CONF_AGENT_ENABLED: True,
        CONF_AGENT_NAME: name,
        CONF_PRIORITY: priority,
        CONF_TIMEOUT: 5,
    }


def router_agent(entity_id: str, name: str = "Routing agent") -> dict[str, Any]:
    """Return an integrated router agent (HA conversation entity, priority 0)."""
    return {
        **_base(AGENT_TYPE_INTEGRATED, name, PRIORITY_ROUTER),
        CONF_IS_ROUTER: True,
        CONF_ENTITY_ID: entity_id,
    }


def integrated_agent(entity_id: str, priority: int, name: str | None = None) -> dict[str, Any]:
    """Return an AGENT_TYPE_INTEGRATED processing agent (user-selected HA entity)."""
    return {
        **_base(AGENT_TYPE_INTEGRATED, name or entity_id, priority),
        CONF_ENTITY_ID: entity_id,
    }


def local_ha_agent(priority: int, *, assist_mode: bool = True) -> dict[str, Any]:
    """Return an AGENT_TYPE_LOCAL_HA agent (always conversation.home_assistant)."""
    return {
        **_base(AGENT_TYPE_LOCAL_HA, "Home Assistant", priority),
        CONF_ENTITY_ID: "conversation.home_assistant",
        CONF_AGENT_ASSIST_MODE: assist_mode,
    }


def ollama_agent(priority: int, name: str = "Direct Ollama") -> dict[str, Any]:
    """Return a direct-HTTP AGENT_TYPE_OLLAMA agent."""
    return {
        **_base(AGENT_TYPE_OLLAMA, name, priority),
        CONF_OLLAMA_URL: OLLAMA_URL,
        CONF_OLLAMA_MODEL: OLLAMA_MODEL,
    }


def web_search_agent(priority: int, name: str = "Web search") -> dict[str, Any]:
    """Return an AGENT_TYPE_WEB_SEARCH agent using Brave Search."""
    return {
        **_base(AGENT_TYPE_WEB_SEARCH, name, priority),
        CONF_SEARCH_PROVIDER: SEARCH_PROVIDER_BRAVE,
        CONF_SEARCH_API_KEY: "test-brave-key",
    }
