"""Fixtures for NeuralBridge tests."""

from __future__ import annotations

import warnings
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import pytest
from aiohttp.web_exceptions import NotAppKeyWarning
from homeassistant.config_entries import ConfigEntryState
from homeassistant.setup import async_setup_component
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.neuralbridge.agent_benchmark import AgentBenchmarker
from custom_components.neuralbridge.circuit_breaker import CircuitBreaker
from custom_components.neuralbridge.const import CONF_AGENTS, DOMAIN
from custom_components.neuralbridge.entity_context import EntityContextCache
from custom_components.neuralbridge.preference_memory import PreferenceMemory
from custom_components.neuralbridge.response_cache import ResponseCache
from custom_components.neuralbridge.runtime_data import NeuralBridgeData
from custom_components.neuralbridge.session_memory import SessionMemory
from custom_components.neuralbridge.statistics import AgentStatistics
from tests import hypothesis_profiles  # noqa: F401  (registers and loads Hypothesis profiles)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Iterator

    from homeassistant.config_entries import ConfigEntry
    from homeassistant.core import HomeAssistant

type RuntimeDataFactory = Callable[..., NeuralBridgeData]


@pytest.fixture
def mock_config_entry() -> MockConfigEntry:
    """Return a mock config entry with the structure created by async_step_user."""
    return MockConfigEntry(
        domain=DOMAIN,
        title="NeuralBridge",
        data={CONF_AGENTS: []},
        unique_id="test_unique_id",
    )


def build_runtime_data(
    hass: HomeAssistant, entry: ConfigEntry, **overrides: Any
) -> NeuralBridgeData:
    """Attach a ``NeuralBridgeData`` to *entry* and return it.

    Every field defaults to a fresh real object; keyword overrides (for example
    ``benchmarker=mock``) replace individual fields.
    """
    fields: dict[str, Any] = {
        "statistics": AgentStatistics(),
        "response_cache": ResponseCache(),
        "session_memory": SessionMemory(),
        "circuit_breaker": CircuitBreaker(),
        "entity_context": EntityContextCache(),
        "benchmarker": AgentBenchmarker(hass),
        "preference_memory": PreferenceMemory(hass, entry.entry_id),
    }
    fields.update(overrides)
    data = NeuralBridgeData(**fields)
    entry.runtime_data = data
    return data


@pytest.fixture
def make_runtime_data(hass: HomeAssistant) -> RuntimeDataFactory:
    """Return :func:`build_runtime_data` bound to the test's ``hass``."""

    def _make(entry: ConfigEntry, **overrides: Any) -> NeuralBridgeData:
        return build_runtime_data(hass, entry, **overrides)

    return _make


@contextmanager
def ha_http_warning_ignored() -> Iterator[None]:
    """Ignore the aiohttp NotAppKeyWarning raised by HA's own http component.

    The conversation component pulls in http, which still uses string aiohttp
    app keys; the warning is Home Assistant's, not ours.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotAppKeyWarning)
        yield


async def setup_integration(hass: HomeAssistant, entry: MockConfigEntry) -> None:
    """Load NeuralBridge for real through the config entries manager.

    The test must request the ``enable_custom_integrations`` fixture.
    """
    with ha_http_warning_ignored():
        assert await async_setup_component(hass, "homeassistant", {})
        entry.add_to_hass(hass)
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()
    assert entry.state is ConfigEntryState.LOADED


@pytest.fixture
async def loaded_entry(
    hass: HomeAssistant,
    enable_custom_integrations: None,
    mock_config_entry: MockConfigEntry,
) -> AsyncGenerator[MockConfigEntry]:
    """Return ``mock_config_entry`` fully set up; unload it again afterwards."""
    await setup_integration(hass, mock_config_entry)
    yield mock_config_entry
    if mock_config_entry.state is ConfigEntryState.LOADED:
        assert await hass.config_entries.async_unload(mock_config_entry.entry_id)
