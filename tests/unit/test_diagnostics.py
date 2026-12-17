"""Tests for the config entry diagnostics download (diagnostics.py)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from homeassistant.components.diagnostics import REDACTED
from pytest_homeassistant_custom_component.common import MockConfigEntry
from pytest_homeassistant_custom_component.components.diagnostics import (
    get_diagnostics_for_config_entry,
)

from custom_components.neuralbridge.benchmark_models import BenchmarkStatus
from custom_components.neuralbridge.const import (
    AGENT_TYPE_OLLAMA,
    AGENT_TYPE_WEB_SEARCH,
    CONF_AGENT_NAME,
    CONF_AGENT_TYPE,
    CONF_AGENTS,
    CONF_GUARD_RAIL_RULES,
    CONF_HIGH_STAKES_SECRET,
    CONF_OLLAMA_MODEL,
    CONF_OLLAMA_URL,
    CONF_PRIORITY,
    CONF_ROUTER_CUSTOM_PROMPT,
    CONF_SEARCH_API_KEY,
    CONF_SYSTEM_PROMPT,
    DOMAIN,
)
from tests.conftest import ha_http_warning_ignored, setup_integration

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from homeassistant.core import HomeAssistant
    from pytest_homeassistant_custom_component.typing import ClientSessionGenerator

_SECRETS = (
    "sk-brave-SECRET",
    "http://user:pa55@ollama.lan:11434",
    "be nice to Alice at 1 Main St",
    "hunter2",
    "my-guard-rule",
    "router prompt with PII",
    "Leeds",
    "conversation text",
    "ollama.lan",
)

_OLLAMA = {
    "id": "ol",
    CONF_AGENT_TYPE: AGENT_TYPE_OLLAMA,
    CONF_AGENT_NAME: "Local",
    CONF_PRIORITY: 10,
    CONF_OLLAMA_URL: "http://user:pa55@ollama.lan:11434",
    CONF_OLLAMA_MODEL: "llama3",
    CONF_SYSTEM_PROMPT: "be nice to Alice at 1 Main St",
}
_SEARCH = {
    "id": "ws",
    CONF_AGENT_TYPE: AGENT_TYPE_WEB_SEARCH,
    CONF_AGENT_NAME: "Brave",
    CONF_PRIORITY: 20,
    CONF_SEARCH_API_KEY: "sk-brave-SECRET",
}


@pytest.fixture
async def diag_entry(
    hass: HomeAssistant, enable_custom_integrations: None
) -> AsyncGenerator[MockConfigEntry]:
    """Load an entry holding every kind of sensitive value, plus runtime state."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="NeuralBridge",
        data={
            CONF_AGENTS: [dict(_OLLAMA), dict(_SEARCH)],
            CONF_HIGH_STAKES_SECRET: "hunter2",
            CONF_GUARD_RAIL_RULES: {"blocked": ["my-guard-rule"]},
        },
        options={CONF_ROUTER_CUSTOM_PROMPT: "router prompt with PII"},
        unique_id="diag",
    )
    await setup_integration(hass, entry)
    data = entry.runtime_data
    await data.preference_memory.upsert("home_city", "Leeds", "location", 1.0, confirmed=True)
    data.session_memory.add_turn("c1", "conversation text", "reply")
    for _ in range(3):
        data.circuit_breaker.record_failure("ws")
    profile = data.benchmarker.get_profile("ol")
    assert profile is not None
    profile.status = BenchmarkStatus.FAILED
    profile.error = "Cannot connect to http://user:pa55@ollama.lan:11434"
    profile.host_group = "remote:ollama.lan:11434"
    yield entry
    assert await hass.config_entries.async_unload(entry.entry_id)


async def _diagnostics(
    hass: HomeAssistant, hass_client: ClientSessionGenerator, entry: MockConfigEntry
) -> dict[str, Any]:
    """Download the diagnostics through Home Assistant's diagnostics API."""
    with ha_http_warning_ignored():
        return dict(await get_diagnostics_for_config_entry(hass, hass_client, entry))


async def test_diagnostics_redact_every_secret(
    hass: HomeAssistant, hass_client: ClientSessionGenerator, diag_entry: MockConfigEntry
) -> None:
    """No secret, URL, user-written text, preference value or host appears anywhere."""
    result = await _diagnostics(hass, hass_client, diag_entry)

    dump = json.dumps(result)
    for secret in _SECRETS:
        assert secret not in dump, secret
    agents = result["entry"]["data"][CONF_AGENTS]
    assert agents[0][CONF_OLLAMA_URL] == REDACTED
    assert agents[0][CONF_SYSTEM_PROMPT] == REDACTED
    assert agents[1][CONF_SEARCH_API_KEY] == REDACTED
    assert result["entry"]["data"][CONF_HIGH_STAKES_SECRET] == REDACTED
    assert result["entry"]["data"][CONF_GUARD_RAIL_RULES] == REDACTED
    assert result["entry"]["options"][CONF_ROUTER_CUSTOM_PROMPT] == REDACTED


async def test_diagnostics_content(
    hass: HomeAssistant, hass_client: ClientSessionGenerator, diag_entry: MockConfigEntry
) -> None:
    """Agents, circuit breakers, profiles and counts are reported."""
    result = await _diagnostics(hass, hass_client, diag_entry)

    assert result["integration_version"] == diag_entry.runtime_data.sw_version
    agents = {a["id"]: a for a in result["agents"]}
    assert agents["ol"] == {
        "id": "ol",
        "type": AGENT_TYPE_OLLAMA,
        "priority": 10,
        "is_router": False,
        "enabled": True,
        "circuit_breaker": {"open": False, "failure_count": 0, "outage_reported": False},
    }
    assert agents["ws"]["circuit_breaker"] == {
        "open": True,
        "failure_count": 3,
        "outage_reported": True,
    }
    profile = result["benchmark_profiles"]["ol"]
    assert profile["status"] == "failed"
    assert profile["error"] == REDACTED
    assert profile["host_group"] == REDACTED
    assert profile["model_name"] == "llama3"
    assert result["preferences"] == {"stored": 1, "confirmed": 1, "max_entries": 25}
    assert result["active_sessions"] == 1
    assert result["statistics"] == {}


async def test_diagnostics_skip_agents_without_profile(
    hass: HomeAssistant, hass_client: ClientSessionGenerator, diag_entry: MockConfigEntry
) -> None:
    """An agent the benchmarker does not know is left out of benchmark_profiles."""
    diag_entry.runtime_data.benchmarker._profiles.pop("ws")

    result = await _diagnostics(hass, hass_client, diag_entry)

    assert set(result["benchmark_profiles"]) == {"ol"}
