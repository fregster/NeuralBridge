"""Setup checks its persistent stores before it starts (test-before-setup)."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from homeassistant.config_entries import ConfigEntryState
from homeassistant.exceptions import HomeAssistantError, UnsupportedStorageVersionError
from homeassistant.setup import async_setup_component

from custom_components.neuralbridge.agent_benchmark import AgentBenchmarker
from custom_components.neuralbridge.preference_memory import PreferenceMemory
from tests.conftest import ha_http_warning_ignored

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant
    from pytest_homeassistant_custom_component.common import MockConfigEntry


async def _try_setup(hass: HomeAssistant, entry: MockConfigEntry) -> None:
    """Attempt to set the entry up; the outcome is read from entry.state."""
    with ha_http_warning_ignored():
        assert await async_setup_component(hass, "homeassistant", {})
        entry.add_to_hass(hass)
        await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()


@pytest.mark.parametrize("store", [AgentBenchmarker, PreferenceMemory])
async def test_store_read_failure_retries_setup(
    hass: HomeAssistant,
    enable_custom_integrations: None,
    mock_config_entry: MockConfigEntry,
    store: type,
) -> None:
    """An unreadable store raises ConfigEntryNotReady, so HA retries the setup."""
    error = HomeAssistantError("permission denied")
    with patch.object(store, "async_load", side_effect=error):
        await _try_setup(hass, mock_config_entry)

    assert mock_config_entry.state is ConfigEntryState.SETUP_RETRY
    # The reason is the translated storage_unavailable message.
    assert mock_config_entry.reason is not None
    assert mock_config_entry.reason.startswith("NeuralBridge could not read its stored")
    assert not hasattr(mock_config_entry, "runtime_data")


async def test_store_from_newer_version_fails_setup(
    hass: HomeAssistant, enable_custom_integrations: None, mock_config_entry: MockConfigEntry
) -> None:
    """A store written by a newer version is not transient: setup fails, no retry."""
    error = UnsupportedStorageVersionError("neuralbridge.benchmark", 9, 1)
    with patch.object(AgentBenchmarker, "async_load", side_effect=error):
        await _try_setup(hass, mock_config_entry)

    assert mock_config_entry.state is ConfigEntryState.SETUP_ERROR
