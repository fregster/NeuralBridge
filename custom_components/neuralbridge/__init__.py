"""The NeuralBridge integration."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from homeassistant.const import Platform
from homeassistant.exceptions import (
    ConfigEntryNotReady,
    HomeAssistantError,
    UnsupportedStorageVersionError,
)
from homeassistant.helpers import config_validation as cv
from homeassistant.loader import async_get_integration

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant
    from homeassistant.helpers.typing import ConfigType

from .agent_benchmark import AgentBenchmarker
from .circuit_breaker import CircuitBreaker
from .const import (
    CONF_AGENTS,
    CONF_BENCHMARK_DEBUG_LOGGING,
    CONF_BENCHMARK_INTER_PROBE_DELAY,
    CONF_BENCHMARK_WARM_UP_DELAY,
    CONF_PREFERENCE_MAX_ENTRIES,
    CONF_RESPONSE_CACHE_ENABLED,
    CONF_RESPONSE_CACHE_SEMANTIC,
    CONF_RESPONSE_CACHE_TTL,
    CONF_SEMANTIC_CACHE_TTL,
    DEFAULT_BENCHMARK_DEBUG_LOGGING,
    DEFAULT_BENCHMARK_INTER_PROBE_DELAY,
    DEFAULT_BENCHMARK_WARM_UP_DELAY,
    DEFAULT_CIRCUIT_BREAKER_COOLDOWN,
    DEFAULT_CIRCUIT_BREAKER_THRESHOLD,
    DEFAULT_PREFERENCE_MAX_ENTRIES,
    DEFAULT_RESPONSE_CACHE_ENABLED,
    DEFAULT_RESPONSE_CACHE_SEMANTIC,
    DEFAULT_RESPONSE_CACHE_TTL,
    DEFAULT_SEMANTIC_CACHE_TTL,
    DOMAIN,
)
from .entity_context import EntityContextCache
from .languages_loader import async_preload_all_languages
from .preference_memory import PreferenceMemory
from .response_cache import ResponseCache
from .runtime_data import NeuralBridgeConfigEntry, NeuralBridgeData, merged_config
from .services import async_setup_services
from .session_memory import SessionMemory
from .statistics import AgentStatistics

_LOGGER = logging.getLogger(__name__)

PLATFORMS: list[Platform] = [Platform.CONVERSATION, Platform.SENSOR]

CONFIG_SCHEMA = cv.empty_config_schema(DOMAIN)


async def async_setup(hass: HomeAssistant, config: ConfigType) -> bool:  # noqa: ARG001
    """Register the NeuralBridge actions once, independent of config entries."""
    async_setup_services(hass)
    return True


async def async_setup_entry(hass: HomeAssistant, entry: NeuralBridgeConfigEntry) -> bool:
    """Set up NeuralBridge from a config entry."""
    _LOGGER.debug("Setting up NeuralBridge integration")

    # Create shared objects and store alongside config data
    statistics = AgentStatistics()
    config = merged_config(entry)
    cache_enabled = config.get(CONF_RESPONSE_CACHE_ENABLED, DEFAULT_RESPONSE_CACHE_ENABLED)
    cache_ttl = config.get(CONF_RESPONSE_CACHE_TTL, DEFAULT_RESPONSE_CACHE_TTL)
    cache_semantic = config.get(CONF_RESPONSE_CACHE_SEMANTIC, DEFAULT_RESPONSE_CACHE_SEMANTIC)
    cache_semantic_ttl = config.get(CONF_SEMANTIC_CACHE_TTL, DEFAULT_SEMANTIC_CACHE_TTL)
    response_cache = ResponseCache(
        enabled=cache_enabled,
        ttl_seconds=cache_ttl,
        semantic=cache_semantic,
        semantic_ttl_seconds=cache_semantic_ttl,
    )
    session_memory = SessionMemory()
    circuit_breaker = CircuitBreaker(
        failure_threshold=DEFAULT_CIRCUIT_BREAKER_THRESHOLD,
        cooldown_seconds=DEFAULT_CIRCUIT_BREAKER_COOLDOWN,
    )

    # Pre-load language files in an executor so later synchronous get_string /
    # list_available_languages calls never block the event loop.
    await async_preload_all_languages(hass)

    entity_context = EntityContextCache()

    # Feature 14 — Agent Benchmark Profiling
    warm_up_delay = config.get(CONF_BENCHMARK_WARM_UP_DELAY, DEFAULT_BENCHMARK_WARM_UP_DELAY)
    debug_probes = config.get(CONF_BENCHMARK_DEBUG_LOGGING, DEFAULT_BENCHMARK_DEBUG_LOGGING)
    inter_probe_delay = config.get(
        CONF_BENCHMARK_INTER_PROBE_DELAY, DEFAULT_BENCHMARK_INTER_PROBE_DELAY
    )
    benchmarker = AgentBenchmarker(
        hass,
        warm_up_delay_seconds=int(warm_up_delay),
        debug_probes=bool(debug_probes),
        inter_probe_delay_seconds=int(inter_probe_delay),
        config_entry=entry,
    )

    # Feature 15 — Adaptive Preference Learning
    max_entries = int(config.get(CONF_PREFERENCE_MAX_ENTRIES, DEFAULT_PREFERENCE_MAX_ENTRIES))
    preference_memory = PreferenceMemory(hass, entry.entry_id, max_entries=max_entries)
    await _async_load_stores(benchmarker, preference_memory)

    integration = await async_get_integration(hass, DOMAIN)
    entry.runtime_data = NeuralBridgeData(
        statistics=statistics,
        response_cache=response_cache,
        session_memory=session_memory,
        circuit_breaker=circuit_breaker,
        entity_context=entity_context,
        benchmarker=benchmarker,
        preference_memory=preference_memory,
        sw_version=str(integration.version) if integration.version else None,
    )

    # Schedule benchmark runs for all configured agents. Each run is a background
    # task tied to the entry, so unloading the entry cancels it.
    agents: list[dict[str, Any]] = config.get(CONF_AGENTS, [])
    for agent_config in agents:
        agent_id: str = agent_config.get("id", "")
        if not agent_id:
            continue
        profile = benchmarker.ensure_profile(agent_config)
        if profile.re_benchmark_on_save:
            await benchmarker.async_schedule_benchmark(agent_id, agent_config)

    # Set up platforms (conversation + sensor)
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)

    # Register update listener for when config entry is updated
    entry.async_on_unload(entry.add_update_listener(async_reload_entry))

    return True


async def _async_load_stores(*stores: AgentBenchmarker | PreferenceMemory) -> None:
    """Load the persistent stores, or report a transient storage failure.

    Home Assistant itself recovers from corrupt store files (it renames them and
    starts empty), so an error reaching here is an I/O failure that a retry can
    fix.  A store written by a newer NeuralBridge is not transient and still
    fails the setup.

    Raises:
        ConfigEntryNotReady: When a store cannot be read; HA retries the setup.
    """
    try:
        for store in stores:
            await store.async_load()
    except UnsupportedStorageVersionError:
        raise
    except HomeAssistantError as err:
        raise ConfigEntryNotReady(
            translation_domain=DOMAIN, translation_key="storage_unavailable"
        ) from err


async def async_unload_entry(hass: HomeAssistant, entry: NeuralBridgeConfigEntry) -> bool:
    """Unload a config entry."""
    _LOGGER.debug("Unloading NeuralBridge integration")

    # Cancel pending benchmark tasks now; Home Assistant also cancels every
    # background task created through the entry once the unload completes.
    entry.runtime_data.benchmarker.cancel_all_pending()

    return await hass.config_entries.async_unload_platforms(entry, PLATFORMS)


async def async_reload_entry(hass: HomeAssistant, entry: NeuralBridgeConfigEntry) -> None:
    """Reload the config entry when it changes."""
    await hass.config_entries.async_reload(entry.entry_id)
