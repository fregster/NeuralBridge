"""Typed per-entry runtime state stored on ``ConfigEntry.runtime_data``.

:class:`NeuralBridgeData` holds the shared objects that ``async_setup_entry``
creates and the platforms, services, options flow and diagnostics read.
The merged configuration (``entry.data`` overlaid with ``entry.options``) is
not copied into the runtime data: :func:`merged_config` computes it from the
entry on demand, so it can never go stale.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from homeassistant.config_entries import ConfigEntry

if TYPE_CHECKING:
    from .agent_benchmark import AgentBenchmarker
    from .circuit_breaker import CircuitBreaker
    from .entity_context import EntityContextCache
    from .preference_memory import PreferenceMemory
    from .response_cache import ResponseCache
    from .session_memory import SessionMemory
    from .statistics import AgentStatistics


@dataclass(slots=True)
class NeuralBridgeData:
    """Shared runtime objects for one NeuralBridge config entry."""

    statistics: AgentStatistics
    response_cache: ResponseCache
    session_memory: SessionMemory
    circuit_breaker: CircuitBreaker
    entity_context: EntityContextCache
    benchmarker: AgentBenchmarker
    preference_memory: PreferenceMemory
    sw_version: str | None = None
    """Integration version from the manifest, shown on the service device."""


type NeuralBridgeConfigEntry = ConfigEntry[NeuralBridgeData]


def merged_config(entry: ConfigEntry) -> dict[str, Any]:
    """Return the entry's configuration with options overriding data.

    Args:
        entry: A NeuralBridge config entry.

    Returns:
        A new dict: ``entry.data`` overlaid with ``entry.options``.
    """
    return {**entry.data, **entry.options}


def get_runtime_data(entry: ConfigEntry) -> NeuralBridgeData | None:
    """Return the entry's runtime data, or ``None`` while the entry is not loaded.

    The options flow can run while the entry is unloaded or reloading; Home
    Assistant deletes ``runtime_data`` on unload, so callers outside the
    platforms must use this accessor instead of the attribute.

    Args:
        entry: A NeuralBridge config entry.

    Returns:
        The :class:`NeuralBridgeData`, or ``None`` when it has not been set.
    """
    data = getattr(entry, "runtime_data", None)
    return data if isinstance(data, NeuralBridgeData) else None
