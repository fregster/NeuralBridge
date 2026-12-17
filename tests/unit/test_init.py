"""Unit tests for NeuralBridge integration initialization."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import pytest
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.neuralbridge import async_reload_entry, async_setup_entry, async_unload_entry
from custom_components.neuralbridge.agent_benchmark import AgentBenchmarker
from custom_components.neuralbridge.circuit_breaker import CircuitBreaker
from custom_components.neuralbridge.const import (
    CONF_AGENT_NAME,
    CONF_AGENT_TYPE,
    CONF_AGENTS,
    CONF_PRIORITY,
    DOMAIN,
)
from custom_components.neuralbridge.entity_context import EntityContextCache
from custom_components.neuralbridge.runtime_data import NeuralBridgeData
from custom_components.neuralbridge.statistics import AgentStatistics

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

# async_setup_entry reads the manifest version, which needs the custom integration.
pytestmark = pytest.mark.usefixtures("enable_custom_integrations")


async def test_setup_entry(hass: HomeAssistant, mock_config_entry: MockConfigEntry) -> None:
    """Test setting up the integration."""
    # Use _setup (defined below) which patches async_forward_entry_setups so the
    # test doesn't need the full HA integration loader to be active.
    result = await _setup(hass, mock_config_entry)
    assert result
    assert isinstance(mock_config_entry.runtime_data, NeuralBridgeData)


async def test_unload_entry(hass: HomeAssistant, mock_config_entry: MockConfigEntry) -> None:
    """Test unloading the integration."""
    await _setup(hass, mock_config_entry)
    result = await _unload(hass, mock_config_entry)
    assert result
    assert mock_config_entry.runtime_data.benchmarker._pending_tasks == {}


# ---------------------------------------------------------------------------
# Helpers — mock platform loading so unit tests don't need the full HA loader
# ---------------------------------------------------------------------------

_SETUP_PATCH = "homeassistant.config_entries.ConfigEntries.async_forward_entry_setups"
_UNLOAD_PATCH = "homeassistant.config_entries.ConfigEntries.async_unload_platforms"


async def _setup(hass: HomeAssistant, entry: MockConfigEntry) -> bool:
    """Set up a NeuralBridge entry with platform loading mocked out."""
    entry.add_to_hass(hass)
    with patch(_SETUP_PATCH, return_value=None):
        return await async_setup_entry(hass, entry)


async def _unload(hass: HomeAssistant, entry: MockConfigEntry) -> bool:
    """Unload a NeuralBridge entry with platform unloading mocked out."""
    with patch(_UNLOAD_PATCH, return_value=True):
        return await async_unload_entry(hass, entry)


# ---------------------------------------------------------------------------
# async_reload_entry
# ---------------------------------------------------------------------------


async def test_async_reload_entry_calls_async_reload(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry
) -> None:
    """async_reload_entry delegates to hass.config_entries.async_reload."""
    with patch.object(hass.config_entries, "async_reload", new_callable=AsyncMock) as mock_reload:
        await async_reload_entry(hass, mock_config_entry)

    mock_reload.assert_called_once_with(mock_config_entry.entry_id)


# ---------------------------------------------------------------------------
# Shared objects stored on entry.runtime_data
# ---------------------------------------------------------------------------


async def test_setup_entry_stores_circuit_breaker(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry
) -> None:
    """async_setup_entry stores a CircuitBreaker on runtime_data."""
    await _setup(hass, mock_config_entry)

    assert isinstance(mock_config_entry.runtime_data.circuit_breaker, CircuitBreaker)


async def test_setup_entry_stores_statistics(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry
) -> None:
    """async_setup_entry stores AgentStatistics on runtime_data."""
    await _setup(hass, mock_config_entry)

    assert isinstance(mock_config_entry.runtime_data.statistics, AgentStatistics)


async def test_setup_entry_stores_entity_context_cache(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry
) -> None:
    """async_setup_entry stores an EntityContextCache on runtime_data."""
    await _setup(hass, mock_config_entry)

    assert isinstance(mock_config_entry.runtime_data.entity_context, EntityContextCache)


# ---------------------------------------------------------------------------
# Benchmark scheduling — re_benchmark_on_save
# ---------------------------------------------------------------------------


async def test_setup_entry_schedules_benchmark_when_re_benchmark_on_save(
    hass: HomeAssistant,
) -> None:
    """async_setup_entry creates a benchmark task when re_benchmark_on_save is True."""
    agent_cfg = {
        "id": "bench-agent-1",
        CONF_AGENT_TYPE: "ollama",
        CONF_AGENT_NAME: "Bench Agent",
        CONF_PRIORITY: 10,
        "url": "http://localhost:11434",
        "model": "test-model",
    }
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="NeuralBridge Bench",
        data={CONF_AGENTS: [agent_cfg]},
        unique_id="bench_test_entry",
    )

    scheduled_ids: list[str] = []

    original_ensure = AgentBenchmarker.ensure_profile

    def fake_ensure(self: AgentBenchmarker, cfg: dict) -> object:  # type: ignore[misc]
        profile = original_ensure(self, cfg)
        profile.re_benchmark_on_save = True
        return profile

    async def fake_schedule(self: AgentBenchmarker, agent_id: str, cfg: dict) -> None:  # type: ignore[misc]
        scheduled_ids.append(agent_id)

    with (
        patch(_SETUP_PATCH, return_value=None),
        patch.object(AgentBenchmarker, "ensure_profile", fake_ensure),
        patch.object(AgentBenchmarker, "async_schedule_benchmark", fake_schedule),
    ):
        entry.add_to_hass(hass)
        await async_setup_entry(hass, entry)
        await hass.async_block_till_done()

    assert "bench-agent-1" in scheduled_ids


async def test_setup_entry_skips_benchmark_when_profile_is_current(
    hass: HomeAssistant,
) -> None:
    """No benchmark is scheduled for an agent whose profile does not ask for one."""
    agent_cfg = {"id": "done-agent", CONF_AGENT_TYPE: "ollama", CONF_AGENT_NAME: "Done"}
    entry = MockConfigEntry(domain=DOMAIN, data={CONF_AGENTS: [agent_cfg]})
    original_ensure = AgentBenchmarker.ensure_profile

    def fake_ensure(self: AgentBenchmarker, cfg: dict) -> object:  # type: ignore[misc]
        profile = original_ensure(self, cfg)
        profile.re_benchmark_on_save = False
        return profile

    schedule = AsyncMock()
    with (
        patch(_SETUP_PATCH, return_value=None),
        patch.object(AgentBenchmarker, "ensure_profile", fake_ensure),
        patch.object(AgentBenchmarker, "async_schedule_benchmark", schedule),
    ):
        entry.add_to_hass(hass)
        assert await async_setup_entry(hass, entry)

    schedule.assert_not_awaited()


# ---------------------------------------------------------------------------
# __init__.py line 110 — continue when agent_id is empty
# ---------------------------------------------------------------------------


async def test_setup_entry_skips_agent_without_id(
    hass: "HomeAssistant",
) -> None:
    """async_setup_entry continues past agents that have no id field (line 110)."""
    agent_no_id = {
        # 'id' field intentionally absent — triggers the empty-id continue
        CONF_AGENT_TYPE: "ollama",
        CONF_AGENT_NAME: "No ID Agent",
        CONF_PRIORITY: 10,
    }
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="NeuralBridge No ID",
        data={CONF_AGENTS: [agent_no_id]},
        unique_id="no_id_test_entry",
    )

    async def fake_schedule(  # type: ignore[misc]
        self: AgentBenchmarker, agent_id: str, cfg: dict
    ) -> None:
        pass

    with (
        patch(_SETUP_PATCH, return_value=None),
        patch.object(AgentBenchmarker, "async_schedule_benchmark", fake_schedule),
    ):
        entry.add_to_hass(hass)
        result = await async_setup_entry(hass, entry)

    assert result  # setup should still succeed
