"""Entity metadata of the sensors: category, default enablement, parallel updates."""

from __future__ import annotations

from typing import TYPE_CHECKING

from homeassistant.const import EntityCategory
from homeassistant.helpers import entity_registry as er
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.neuralbridge import conversation, sensor
from custom_components.neuralbridge.agent_benchmark import AgentBenchmarker
from custom_components.neuralbridge.circuit_breaker import CircuitBreaker
from custom_components.neuralbridge.const import (
    AGENT_TYPE_INTEGRATED,
    CONF_AGENT_NAME,
    CONF_AGENT_TYPE,
    CONF_AGENTS,
    CONF_PRIORITY,
    DOMAIN,
)
from custom_components.neuralbridge.sensor import NeuralBridgeAgentSensor
from custom_components.neuralbridge.statistics import AgentStatistics
from tests.conftest import setup_integration

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

_AGENT = {
    "id": "p1",
    CONF_AGENT_TYPE: AGENT_TYPE_INTEGRATED,
    CONF_AGENT_NAME: "Llama3",
    CONF_PRIORITY: 10,
}


def test_parallel_updates_unlimited() -> None:
    """Both platforms declare PARALLEL_UPDATES = 0 (push-only, independent requests)."""
    assert sensor.PARALLEL_UPDATES == 0
    assert conversation.PARALLEL_UPDATES == 0


async def test_sensor_categories_and_default_enablement(
    hass: HomeAssistant, enable_custom_integrations: None
) -> None:
    """All sensors are diagnostic; only the per-agent sensors are disabled by default."""
    entry = MockConfigEntry(domain=DOMAIN, data={CONF_AGENTS: [dict(_AGENT)]})
    await setup_integration(hass, entry)
    ent_reg = er.async_get(hass)

    expected = {
        f"{entry.entry_id}_stats": None,
        f"{entry.entry_id}_preferences": None,
        f"{entry.entry_id}_p1_agent": er.RegistryEntryDisabler.INTEGRATION,
    }
    for unique_id, disabled_by in expected.items():
        entity_id = ent_reg.async_get_entity_id("sensor", DOMAIN, unique_id)
        assert entity_id is not None
        registry_entry = ent_reg.async_get(entity_id)
        assert registry_entry is not None
        assert registry_entry.entity_category is EntityCategory.DIAGNOSTIC
        assert registry_entry.disabled_by is disabled_by

    conv_id = ent_reg.async_get_entity_id("conversation", DOMAIN, entry.entry_id)
    assert conv_id is not None
    conv_entry = ent_reg.async_get(conv_id)
    assert conv_entry is not None
    assert conv_entry.entity_category is None
    assert conv_entry.disabled_by is None

    assert await hass.config_entries.async_unload(entry.entry_id)


def test_agent_sensor_without_benchmark_profile(hass: HomeAssistant) -> None:
    """An agent the benchmarker has no profile for has no benchmark attribute."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    agent_sensor = NeuralBridgeAgentSensor(
        entry, dict(_AGENT), AgentStatistics(), CircuitBreaker(), AgentBenchmarker(hass)
    )

    assert "benchmark" not in agent_sensor.extra_state_attributes


def test_agent_sensor_profile_never_benchmarked(hass: HomeAssistant) -> None:
    """A profile without a benchmark timestamp reports last_benchmarked as None."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    benchmarker = AgentBenchmarker(hass)
    benchmarker.ensure_profile(dict(_AGENT))
    agent_sensor = NeuralBridgeAgentSensor(
        entry, dict(_AGENT), AgentStatistics(), CircuitBreaker(), benchmarker
    )

    assert agent_sensor.extra_state_attributes["benchmark"]["last_benchmarked"] is None
