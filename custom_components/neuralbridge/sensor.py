"""NeuralBridge sensor entities.

Provides two entity types:
- NeuralBridgeStatsSensor: one per config entry; overall routing request count.
- NeuralBridgeAgentSensor: one per configured agent; per-agent metrics and
  capability attributes (agent type, priority, guard rails, circuit breaker, etc.).

Updates are pushed from the conversation entity via the HA dispatcher rather
than polled.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from homeassistant.components.sensor import SensorEntity, SensorStateClass
from homeassistant.const import EntityCategory

from .const import (
    AGENT_TYPE_LOCAL_HA,
    AGENT_TYPE_OLLAMA,
    CONF_AGENT_CACHE_ENABLED,
    CONF_AGENT_ENABLED,
    CONF_AGENT_NAME,
    CONF_AGENT_TYPE,
    CONF_AGENTS,
    CONF_GUARD_RAIL_ENABLED_FOR_AGENT,
    CONF_OLLAMA_MODEL,
    CONF_PRIORITY,
    DEFAULT_AGENT_CACHE_ENABLED,
    DEFAULT_AGENT_ENABLED,
    DEFAULT_GUARD_RAIL_ENABLED_FOR_AGENT,
    PRIORITY_ROUTER,
    SIGNAL_PREFERENCES_UPDATED,
    SIGNAL_STATS_UPDATED,
)
from .entity import NeuralBridgeEntity

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigEntry
    from homeassistant.core import HomeAssistant
    from homeassistant.helpers.entity_platform import AddEntitiesCallback

    from .agent_benchmark import AgentBenchmarker
    from .circuit_breaker import CircuitBreaker
    from .preference_memory import PreferenceMemory
    from .runtime_data import NeuralBridgeConfigEntry
    from .statistics import AgentStatistics, AgentStats


# Entities only write state on dispatcher pushes; nothing to serialise.
PARALLEL_UPDATES = 0


async def async_setup_entry(
    hass: HomeAssistant,  # noqa: ARG001 - platform setup signature required by HA
    config_entry: NeuralBridgeConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up the NeuralBridge sensor entities.

    Creates one global statistics sensor and one per-agent sensor for every
    agent configured in the integration.

    Args:
        hass: Home Assistant instance.
        config_entry: The integration's config entry.
        async_add_entities: Callback to register new entities.
    """
    data = config_entry.runtime_data
    statistics = data.statistics
    circuit_breaker = data.circuit_breaker
    benchmarker = data.benchmarker
    preference_memory = data.preference_memory
    agents: list[dict[str, Any]] = config_entry.data.get(CONF_AGENTS, [])

    entities: list[SensorEntity] = [NeuralBridgeStatsSensor(config_entry, statistics)]
    entities.extend(
        NeuralBridgeAgentSensor(config_entry, agent, statistics, circuit_breaker, benchmarker)
        for agent in agents
    )
    entities.append(NeuralBridgePreferencesSensor(config_entry, preference_memory))
    async_add_entities(entities)


class NeuralBridgeStatsSensor(NeuralBridgeEntity, SensorEntity):
    """Sensor entity reporting NeuralBridge routing statistics.

    State: total routing requests since last HA restart.
    Attributes: per-agent breakdown (requests, successes, failures, timeouts,
                avg_latency_ms, success_rate).
    """

    _attr_translation_key = "statistics"
    _attr_entity_category = EntityCategory.DIAGNOSTIC
    _attr_native_unit_of_measurement = "requests"
    _attr_state_class = SensorStateClass.TOTAL_INCREASING
    _update_signal = SIGNAL_STATS_UPDATED

    def __init__(self, config_entry: ConfigEntry, statistics: AgentStatistics) -> None:
        """Initialise the sensor.

        Args:
            config_entry: The integration's config entry.
            statistics: Shared statistics tracker written to by the conversation entity.
        """
        super().__init__(config_entry, "stats")
        self._statistics = statistics

    @property
    def native_value(self) -> int:
        """Return the total number of routing requests as the sensor state.

        Returns:
            Total request count across all agents.
        """
        return self._statistics.total_requests()

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return per-agent statistics as sensor attributes.

        Returns:
            Dictionary keyed by agent name with stats dicts as values.
        """
        return self._statistics.get_all()


class NeuralBridgeAgentSensor(NeuralBridgeEntity, SensorEntity):
    """Per-agent sensor exposing operational metrics and capability attributes.

    State: total routing requests routed to this agent since last HA restart.
    Attributes: agent type, priority, guard rails status, circuit breaker state,
                response time, success rate, queries per hour, and (for routers)
                block count and block rate.
    """

    # One sensor per agent is noisy on most dashboards; users enable the ones they want.
    _attr_entity_category = EntityCategory.DIAGNOSTIC
    _attr_entity_registry_enabled_default = False
    _attr_native_unit_of_measurement = "requests"
    _attr_state_class = SensorStateClass.TOTAL_INCREASING
    _update_signal = SIGNAL_STATS_UPDATED

    def __init__(
        self,
        config_entry: ConfigEntry,
        agent_config: dict[str, Any],
        statistics: AgentStatistics,
        circuit_breaker: CircuitBreaker,
        benchmarker: AgentBenchmarker | None = None,
    ) -> None:
        """Initialise the per-agent sensor.

        Args:
            config_entry:  The integration's config entry.
            agent_config:  Configuration dict for this specific agent.
            statistics:    Shared statistics tracker.
            circuit_breaker: Shared circuit breaker for reading per-agent state.
            benchmarker:   Optional shared benchmarker for capability attributes.
        """
        self._agent_id: str = agent_config.get("id", "")
        super().__init__(config_entry, f"{self._agent_id}_agent")
        self._agent_config = agent_config
        self._statistics = statistics
        self._circuit_breaker = circuit_breaker
        self._benchmarker = benchmarker
        agent_name: str = agent_config.get(CONF_AGENT_NAME, "Unknown")
        is_router = agent_config.get(CONF_PRIORITY, 1) == PRIORITY_ROUTER
        # Router and processing agents differ only in their icon (icons.json).
        self._attr_translation_key = "router_agent" if is_router else "agent"
        self._attr_translation_placeholders = {"agent_name": agent_name}

    @property
    def native_value(self) -> int:
        """Return the total number of requests routed to this agent.

        Returns:
            Request count for this agent, or 0 if no requests recorded yet.
        """
        stats: AgentStats | None = self._statistics.get_agent_stats(self._agent_id)
        return stats.requests if stats is not None else 0

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return agent metrics and capabilities as sensor attributes.

        Returns:
            Dictionary with operational metrics and static capability info.
        """
        agent_type: str = self._agent_config.get(CONF_AGENT_TYPE, "")
        priority: int = self._agent_config.get(CONF_PRIORITY, 50)
        is_router = priority == PRIORITY_ROUTER
        stats: AgentStats | None = self._statistics.get_agent_stats(self._agent_id)

        attrs: dict[str, Any] = {
            "agent_type": agent_type,
            "priority": priority,
            "is_router": is_router,
            "enabled": self._agent_config.get(CONF_AGENT_ENABLED, DEFAULT_AGENT_ENABLED),
            "guard_rails_enabled": self._agent_config.get(
                CONF_GUARD_RAIL_ENABLED_FOR_AGENT, DEFAULT_GUARD_RAIL_ENABLED_FOR_AGENT
            ),
            "cache_enabled": self._agent_config.get(
                CONF_AGENT_CACHE_ENABLED, DEFAULT_AGENT_CACHE_ENABLED
            ),
            "can_control_local_devices": agent_type == AGENT_TYPE_LOCAL_HA,
            "circuit_breaker": (
                "open" if self._circuit_breaker.is_open(self._agent_id) else "closed"
            ),
        }

        if agent_type == AGENT_TYPE_OLLAMA:
            attrs["model"] = self._agent_config.get(CONF_OLLAMA_MODEL, "")

        if stats is not None:
            attrs.update(
                {
                    "successes": stats.successes,
                    "failures": stats.failures,
                    "timeouts": stats.timeouts,
                    "success_rate": stats.success_rate,
                    "avg_response_time_ms": stats.avg_latency_ms,
                    "queries_per_hour": stats.queries_per_hour,
                }
            )
            if is_router:
                attrs["blocks"] = stats.blocks
                attrs["block_rate"] = stats.block_rate

        # Benchmark sub-dict (Feature 14)
        if self._benchmarker is not None:
            profile = self._benchmarker.get_profile(self._agent_id)
            if profile is not None:
                import datetime  # noqa: PLC0415

                last_ts = None
                if profile.benchmark_timestamp is not None:
                    try:
                        last_ts = datetime.datetime.fromtimestamp(
                            profile.benchmark_timestamp, tz=datetime.timezone.utc
                        ).isoformat()
                    except OSError, OverflowError, ValueError:
                        last_ts = str(profile.benchmark_timestamp)

                attrs["benchmark"] = {
                    "status": profile.status.value,
                    "probe_suite_version": profile.probe_suite_version,
                    "capability_score": profile.capability_score,
                    "score_instruction_following": profile.score_instruction_following,
                    "score_reasoning": profile.score_reasoning,
                    "score_smart_home_intent": profile.score_smart_home_intent,
                    "score_factual": profile.score_factual,
                    "score_memory": profile.score_memory,
                    "score_structured_output": profile.score_structured_output,
                    "score_creative_generation": profile.score_creative_generation,
                    "score_verbosity_calibration": profile.score_verbosity_calibration,
                    "score_robustness": profile.score_robustness,
                    "score_safety_refusal": profile.score_safety_refusal,
                    "median_latency_ms": profile.median_latency_ms,
                    "p95_latency_ms": profile.p95_latency_ms,
                    "probe_tokens_per_sec": profile.probe_tokens_per_sec,
                    "probe_prompt_tps": profile.probe_prompt_tps,
                    "realworld_tokens_per_sec": profile.realworld_tokens_per_sec,
                    "realworld_sample_count": profile.realworld_sample_count,
                    "model_family": profile.model_family,
                    "parameter_count_billions": profile.parameter_count_billions,
                    "quantization": profile.quantization,
                    "context_window": profile.context_window,
                    "last_benchmarked": last_ts,
                    "re_benchmark_on_save": profile.re_benchmark_on_save,
                }

        return attrs


class NeuralBridgePreferencesSensor(NeuralBridgeEntity, SensorEntity):
    """Sensor entity exposing the adaptive preference memory for one config entry.

    State: number of confirmed (active) preferences.
    Attributes: full list of all preference entries (confirmed + unconfirmed),
                pending_count, total_stored, and max_entries capacity.

    Updates are pushed via SIGNAL_PREFERENCES_UPDATED whenever the preference
    store is mutated.
    """

    _attr_translation_key = "preferences"
    _attr_entity_category = EntityCategory.DIAGNOSTIC
    _attr_native_unit_of_measurement = "preferences"
    _attr_state_class = SensorStateClass.MEASUREMENT
    _update_signal = SIGNAL_PREFERENCES_UPDATED

    def __init__(
        self,
        config_entry: ConfigEntry,
        preference_memory: PreferenceMemory,
    ) -> None:
        """Initialise the preferences sensor.

        Args:
            config_entry: The integration's config entry.
            preference_memory: Shared preference memory instance.
        """
        super().__init__(config_entry, "preferences")
        self._preference_memory = preference_memory

    @property
    def native_value(self) -> int:
        """Return the count of confirmed preferences.

        Returns:
            Number of confirmed preference entries currently active.
        """
        return len(self._preference_memory.all_confirmed())

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return all preference entries and summary counts as sensor attributes.

        Returns:
            Dictionary with keys: preferences, pending_count, total_stored, max_entries.
        """
        all_entries = self._preference_memory.all_entries()
        confirmed_count = sum(1 for e in all_entries if e.confirmed)
        return {
            "preferences": [
                {
                    "key": e.key,
                    "value": e.value,
                    "category": e.category,
                    "confirmed": e.confirmed,
                    "confidence": e.confidence,
                    "suggestion_count": e.suggestion_count,
                    "created_at": e.created_at,
                    "updated_at": e.updated_at,
                }
                for e in all_entries
            ],
            "pending_count": len(all_entries) - confirmed_count,
            "total_stored": len(all_entries),
            "max_entries": self._preference_memory.max_entries,
        }
