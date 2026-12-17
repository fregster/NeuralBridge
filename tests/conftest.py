"""Fixtures for NeuralBridge tests."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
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

if TYPE_CHECKING:
    from collections.abc import Callable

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
