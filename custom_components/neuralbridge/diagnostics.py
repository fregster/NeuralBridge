"""Build the redacted diagnostics download of a NeuralBridge config entry.

Secrets (API keys, the high-stakes secret), URLs (they may embed credentials),
user-written text (prompts, guard-rail rules) and host names are redacted.
Preferences and conversations are reported as counts only, never as values.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from homeassistant.components.diagnostics import async_redact_data

from .const import (
    CONF_AGENT_ENABLED,
    CONF_AGENT_TYPE,
    CONF_AGENTS,
    CONF_DEFAULT_PROMPT,
    CONF_GUARD_RAIL_RULES,
    CONF_HIGH_STAKES_SECRET,
    CONF_OLLAMA_URL,
    CONF_PRIORITY,
    CONF_ROUTER_CUSTOM_PROMPT,
    CONF_SEARCH_ANSWERS_API_KEY,
    CONF_SEARCH_API_KEY,
    CONF_SYSTEM_PROMPT,
    DEFAULT_AGENT_ENABLED,
    PRIORITY_ROUTER,
)
from .runtime_data import merged_config

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from .runtime_data import NeuralBridgeConfigEntry, NeuralBridgeData

TO_REDACT_CONFIG: Final = {
    CONF_SEARCH_API_KEY,
    CONF_SEARCH_ANSWERS_API_KEY,
    CONF_HIGH_STAKES_SECRET,
    CONF_OLLAMA_URL,
    "url",
    "api_key",
    CONF_SYSTEM_PROMPT,
    CONF_DEFAULT_PROMPT,
    CONF_ROUTER_CUSTOM_PROMPT,
    CONF_GUARD_RAIL_RULES,
}
"""Credentials, URLs and free text the user wrote into the configuration."""

TO_REDACT_PROFILE: Final = {"error", "host_group"}
"""Benchmark errors can quote URLs; host groups name the user's hosts."""


async def async_get_config_entry_diagnostics(
    hass: HomeAssistant,  # noqa: ARG001 - signature required by HA
    entry: NeuralBridgeConfigEntry,
) -> dict[str, Any]:
    """Return redacted diagnostics for *entry*.

    Args:
        hass: Home Assistant instance.
        entry: The loaded NeuralBridge config entry.

    Returns:
        JSON-serialisable diagnostics data.
    """
    data = entry.runtime_data
    agents: list[dict[str, Any]] = merged_config(entry).get(CONF_AGENTS, [])
    return {
        "entry": {
            "title": entry.title,
            "version": entry.version,
            "data": async_redact_data(dict(entry.data), TO_REDACT_CONFIG),
            "options": async_redact_data(dict(entry.options), TO_REDACT_CONFIG),
        },
        "integration_version": data.sw_version,
        "agents": [_agent_summary(agent, data) for agent in agents],
        "statistics": data.statistics.get_all(),
        "benchmark_profiles": _profiles(agents, data),
        "preferences": _preference_counts(data),
        "active_sessions": data.session_memory.session_count(),
    }


def _agent_summary(agent: dict[str, Any], data: NeuralBridgeData) -> dict[str, Any]:
    """Return the non-sensitive facts about one agent and its circuit breaker."""
    agent_id: str = agent.get("id", "")
    circuit = data.circuit_breaker.get_state(agent_id)
    return {
        "id": agent_id,
        "type": agent.get(CONF_AGENT_TYPE),
        "priority": agent.get(CONF_PRIORITY),
        "is_router": agent.get(CONF_PRIORITY) == PRIORITY_ROUTER,
        "enabled": agent.get(CONF_AGENT_ENABLED, DEFAULT_AGENT_ENABLED),
        "circuit_breaker": {
            "open": circuit.tripped,
            "failure_count": circuit.failure_count,
            "outage_reported": circuit.reported_down,
        },
    }


def _profiles(agents: list[dict[str, Any]], data: NeuralBridgeData) -> dict[str, Any]:
    """Return each configured agent's benchmark profile, redacted."""
    profiles: dict[str, Any] = {}
    for agent in agents:
        agent_id: str = agent.get("id", "")
        profile = data.benchmarker.get_profile(agent_id)
        if profile is not None:
            profiles[agent_id] = async_redact_data(profile.to_dict(), TO_REDACT_PROFILE)
    return profiles


def _preference_counts(data: NeuralBridgeData) -> dict[str, int]:
    """Return how many preferences are stored, without any keys or values."""
    entries = data.preference_memory.all_entries()
    return {
        "stored": len(entries),
        "confirmed": sum(1 for e in entries if e.confirmed),
        "max_entries": data.preference_memory.max_entries,
    }
