"""Tests for the typed per-entry runtime data (runtime_data.py)."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.neuralbridge import async_setup_entry
from custom_components.neuralbridge.agent_benchmark import AgentBenchmarker
from custom_components.neuralbridge.const import CONF_AGENTS, CONF_LANGUAGE, DOMAIN
from custom_components.neuralbridge.preference_memory import PreferenceMemory
from custom_components.neuralbridge.response_cache import ResponseCache
from custom_components.neuralbridge.runtime_data import (
    NeuralBridgeData,
    get_runtime_data,
    merged_config,
)
from custom_components.neuralbridge.session_memory import SessionMemory

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from tests.conftest import RuntimeDataFactory

_SETUP_PATCH = "homeassistant.config_entries.ConfigEntries.async_forward_entry_setups"

# async_setup_entry reads the manifest version, which needs the custom integration.
pytestmark = pytest.mark.usefixtures("enable_custom_integrations")


def test_merged_config_options_override_data() -> None:
    """Options win over data, and keys only in data are kept."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={CONF_AGENTS: [], CONF_LANGUAGE: "en_gb"},
        options={CONF_LANGUAGE: "de"},
    )

    merged = merged_config(entry)

    assert merged == {CONF_AGENTS: [], CONF_LANGUAGE: "de"}


def test_merged_config_returns_a_new_dict() -> None:
    """Mutating the merged dict does not touch the entry."""
    entry = MockConfigEntry(domain=DOMAIN, data={CONF_AGENTS: []})

    merged = merged_config(entry)
    merged["extra"] = 1

    assert "extra" not in entry.data


def test_get_runtime_data_none_when_unset() -> None:
    """An entry that was never set up has no runtime data."""
    entry = MockConfigEntry(domain=DOMAIN, data={})

    assert get_runtime_data(entry) is None


def test_get_runtime_data_ignores_foreign_objects() -> None:
    """Anything other than NeuralBridgeData on runtime_data is treated as absent."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    entry.runtime_data = MagicMock()

    assert get_runtime_data(entry) is None


def test_get_runtime_data_returns_data(
    hass: HomeAssistant, make_runtime_data: RuntimeDataFactory
) -> None:
    """A NeuralBridgeData set on the entry is returned unchanged."""
    entry = MockConfigEntry(domain=DOMAIN, data={})

    data = make_runtime_data(entry)

    assert get_runtime_data(entry) is data


async def test_setup_entry_populates_every_field(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry
) -> None:
    """async_setup_entry stores one typed NeuralBridgeData with all shared objects."""
    mock_config_entry.add_to_hass(hass)
    with patch(_SETUP_PATCH, return_value=None):
        assert await async_setup_entry(hass, mock_config_entry)

    data = mock_config_entry.runtime_data
    assert isinstance(data, NeuralBridgeData)
    assert isinstance(data.benchmarker, AgentBenchmarker)
    assert isinstance(data.preference_memory, PreferenceMemory)
    assert isinstance(data.response_cache, ResponseCache)
    assert isinstance(data.session_memory, SessionMemory)
    assert DOMAIN not in hass.data
