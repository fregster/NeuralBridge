"""Tests for the shared entity base, the service device and entity naming (entity.py)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.device_registry import DeviceEntryType
from homeassistant.helpers.dispatcher import async_dispatcher_send
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.neuralbridge.const import (
    AGENT_TYPE_INTEGRATED,
    CONF_AGENT_NAME,
    CONF_AGENT_TYPE,
    CONF_AGENTS,
    CONF_PRIORITY,
    DOMAIN,
    SIGNAL_STATS_UPDATED,
)
from custom_components.neuralbridge.entity import DEVICE_NAME, build_device_info
from tests.conftest import setup_integration

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from homeassistant.core import HomeAssistant

_COMPONENT_DIR = Path(__file__).parents[2] / "custom_components" / "neuralbridge"
_MANIFEST = json.loads((_COMPONENT_DIR / "manifest.json").read_text(encoding="utf-8"))


def _agent(agent_id: str, name: str, priority: int) -> dict[str, Any]:
    return {
        "id": agent_id,
        CONF_AGENT_TYPE: AGENT_TYPE_INTEGRATED,
        CONF_AGENT_NAME: name,
        CONF_PRIORITY: priority,
    }


@pytest.fixture
async def entry_with_agents(
    hass: HomeAssistant, enable_custom_integrations: None
) -> AsyncGenerator[MockConfigEntry]:
    """Load an entry with a router agent and a processing agent."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="NeuralBridge",
        data={CONF_AGENTS: [_agent("r1", "Router", 0), _agent("p1", "Llama3", 10)]},
        unique_id="entity_test",
    )
    await setup_integration(hass, entry)
    yield entry
    # Benchmarks were scheduled for the agents; unloading cancels them.
    assert await hass.config_entries.async_unload(entry.entry_id)


def test_build_device_info_without_runtime_data() -> None:
    """Device info for an entry that is not set up has no software version."""
    entry = MockConfigEntry(domain=DOMAIN, data={})

    info = build_device_info(entry)

    assert info["identifiers"] == {(DOMAIN, entry.entry_id)}
    assert info["entry_type"] is DeviceEntryType.SERVICE
    assert info["sw_version"] is None


async def test_one_service_device_per_entry(
    hass: HomeAssistant, entry_with_agents: MockConfigEntry
) -> None:
    """The entry has exactly one service device, versioned from the manifest."""
    devices = dr.async_entries_for_config_entry(dr.async_get(hass), entry_with_agents.entry_id)

    assert len(devices) == 1
    device = devices[0]
    assert device.identifiers == {(DOMAIN, entry_with_agents.entry_id)}
    assert device.entry_type is DeviceEntryType.SERVICE
    assert device.name == DEVICE_NAME
    assert device.sw_version == _MANIFEST["version"]


async def test_every_entity_belongs_to_the_device(
    hass: HomeAssistant, entry_with_agents: MockConfigEntry
) -> None:
    """The conversation entity and every sensor are attached to the service device."""
    ent_reg = er.async_get(hass)
    entities = er.async_entries_for_config_entry(ent_reg, entry_with_agents.entry_id)
    device = dr.async_entries_for_config_entry(dr.async_get(hass), entry_with_agents.entry_id)[0]

    assert len(entities) == 5  # conversation + statistics + preferences + 2 agents
    assert all(e.device_id == device.id for e in entities)
    assert all(e.has_entity_name for e in entities)


async def test_unique_ids_and_entity_ids_are_unchanged(
    hass: HomeAssistant, entry_with_agents: MockConfigEntry
) -> None:
    """Unique IDs keep their pre-device format, so existing entity IDs survive."""
    ent_reg = er.async_get(hass)
    entry_id = entry_with_agents.entry_id
    expected = {
        ("conversation", entry_id): "conversation.neuralbridge",
        ("sensor", f"{entry_id}_stats"): "sensor.neuralbridge_statistics",
        ("sensor", f"{entry_id}_preferences"): "sensor.neuralbridge_preferences",
        ("sensor", f"{entry_id}_r1_agent"): "sensor.neuralbridge_router",
        ("sensor", f"{entry_id}_p1_agent"): "sensor.neuralbridge_llama3",
    }

    for (platform, unique_id), entity_id in expected.items():
        assert ent_reg.async_get_entity_id(platform, DOMAIN, unique_id) == entity_id


async def test_translated_entity_names(
    hass: HomeAssistant, entry_with_agents: MockConfigEntry
) -> None:
    """Friendly names come from strings.json, prefixed with the device name."""
    states = {
        "conversation.neuralbridge": "NeuralBridge",
        "sensor.neuralbridge_statistics": "NeuralBridge Statistics",
        "sensor.neuralbridge_preferences": "NeuralBridge Preferences",
    }
    for entity_id, friendly_name in states.items():
        state = hass.states.get(entity_id)
        assert state is not None, entity_id
        assert state.attributes["friendly_name"] == friendly_name
    # Per-agent sensors are disabled by default, so only the registry has their name.
    agent = er.async_get(hass).async_get("sensor.neuralbridge_llama3")
    assert agent is not None
    assert agent.original_name == "Llama3"


async def test_dispatcher_signal_updates_state(
    hass: HomeAssistant, entry_with_agents: MockConfigEntry
) -> None:
    """A stats signal for the entry writes the sensors' new state."""
    entry_with_agents.runtime_data.statistics.record_request("p1", "Llama3")

    async_dispatcher_send(hass, SIGNAL_STATS_UPDATED.format(entry_id=entry_with_agents.entry_id))
    await hass.async_block_till_done()

    state = hass.states.get("sensor.neuralbridge_statistics")
    assert state is not None
    assert state.state == "1"


def test_translation_keys_have_names_and_icons() -> None:
    """Every sensor translation key has a name (strings.json, en.json) and an icon."""
    keys = {"statistics", "preferences", "agent", "router_agent"}
    for name in ("strings.json", "translations/en.json"):
        sensors = json.loads((_COMPONENT_DIR / name).read_text(encoding="utf-8"))["entity"]
        assert keys == sensors["sensor"].keys(), name
    icons = json.loads((_COMPONENT_DIR / "icons.json").read_text(encoding="utf-8"))
    assert keys == icons["entity"]["sensor"].keys()
    services = json.loads((_COMPONENT_DIR / "strings.json").read_text(encoding="utf-8"))
    assert icons["services"].keys() == services["services"].keys()
