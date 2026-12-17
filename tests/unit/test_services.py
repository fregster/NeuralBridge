"""Tests for the NeuralBridge actions (services.py).

The integration is loaded for real through the config entries manager, so the
actions are exercised exactly as Home Assistant registers and calls them.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, patch

import pytest
from homeassistant.exceptions import HomeAssistantError, ServiceValidationError
from homeassistant.setup import async_setup_component
from pytest_homeassistant_custom_component.common import MockConfigEntry, async_capture_events

from custom_components.neuralbridge.agent_benchmark import AgentBenchmarker
from custom_components.neuralbridge.const import (
    AGENT_TYPE_LOCAL_HA,
    AGENT_TYPE_OLLAMA,
    CONF_AGENT_NAME,
    CONF_AGENT_TYPE,
    CONF_AGENTS,
    CONF_PRIORITY,
    DOMAIN,
    EVENT_PREFERENCE_LEARNED,
    SERVICE_CLEAR_CONVERSATION,
    SERVICE_CLEAR_PREFERENCES,
    SERVICE_MANAGE_PREFERENCE,
    SERVICE_RUN_BENCHMARK,
)
from tests.conftest import ha_http_warning_ignored, setup_integration

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

_ALL_SERVICES = (
    SERVICE_CLEAR_CONVERSATION,
    SERVICE_RUN_BENCHMARK,
    SERVICE_CLEAR_PREFERENCES,
    SERVICE_MANAGE_PREFERENCE,
)
_COMPONENT_DIR = Path(__file__).parents[2] / "custom_components" / "neuralbridge"


def _agent(agent_id: str, agent_type: str) -> dict[str, Any]:
    """Return a minimal agent config."""
    return {
        "id": agent_id,
        CONF_AGENT_TYPE: agent_type,
        CONF_AGENT_NAME: f"Agent {agent_id}",
        CONF_PRIORITY: 10,
    }


async def _call(hass: HomeAssistant, service: str, data: dict[str, Any]) -> None:
    """Call a NeuralBridge action and wait for it."""
    await hass.services.async_call(DOMAIN, service, data, blocking=True)


# ---------------------------------------------------------------------------
# Registration: the action-setup rule
# ---------------------------------------------------------------------------


async def test_services_registered_without_a_config_entry(
    hass: HomeAssistant, enable_custom_integrations: None
) -> None:
    """async_setup registers every action even when no entry exists."""
    with ha_http_warning_ignored():
        assert await async_setup_component(hass, "homeassistant", {})
        assert await async_setup_component(hass, DOMAIN, {})

    for service in _ALL_SERVICES:
        assert hass.services.has_service(DOMAIN, service)


async def test_services_survive_unload(hass: HomeAssistant, loaded_entry: MockConfigEntry) -> None:
    """Unloading the entry keeps the actions registered."""
    assert await hass.config_entries.async_unload(loaded_entry.entry_id)

    for service in _ALL_SERVICES:
        assert hass.services.has_service(DOMAIN, service)


@pytest.mark.parametrize(
    ("service", "data"),
    [
        (SERVICE_CLEAR_CONVERSATION, {"conversation_id": "c1"}),
        (SERVICE_RUN_BENCHMARK, {"agent_id": "a1"}),
        (SERVICE_CLEAR_PREFERENCES, {}),
        (SERVICE_MANAGE_PREFERENCE, {"action": "remove", "key": "k"}),
    ],
)
async def test_services_raise_when_no_entry_loaded(
    hass: HomeAssistant, loaded_entry: MockConfigEntry, service: str, data: dict[str, Any]
) -> None:
    """Every action raises a translated validation error once the entry is unloaded."""
    assert await hass.config_entries.async_unload(loaded_entry.entry_id)

    with pytest.raises(ServiceValidationError) as exc_info:
        await _call(hass, service, data)

    assert exc_info.value.translation_domain == DOMAIN
    assert exc_info.value.translation_key == "not_loaded"


# ---------------------------------------------------------------------------
# clear_conversation
# ---------------------------------------------------------------------------


async def test_clear_conversation_clears_session(
    hass: HomeAssistant, loaded_entry: MockConfigEntry
) -> None:
    """clear_conversation removes the session from the entry's session memory."""
    memory = loaded_entry.runtime_data.session_memory
    memory.add_turn("conv-1", "hello", "world")

    await _call(hass, SERVICE_CLEAR_CONVERSATION, {"conversation_id": "conv-1"})

    assert memory.session_count() == 0


async def test_clear_conversation_unknown_id_is_harmless(
    hass: HomeAssistant, loaded_entry: MockConfigEntry
) -> None:
    """An unknown conversation id is not an error (the session may have expired)."""
    await _call(hass, SERVICE_CLEAR_CONVERSATION, {"conversation_id": "missing"})


# ---------------------------------------------------------------------------
# run_benchmark
# ---------------------------------------------------------------------------


@pytest.fixture
async def benchmark_entry(
    hass: HomeAssistant, enable_custom_integrations: None
) -> tuple[MockConfigEntry, AsyncMock]:
    """Load an entry with an Ollama and a LOCAL_HA agent; mock benchmark scheduling."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={CONF_AGENTS: [_agent("ol", AGENT_TYPE_OLLAMA), _agent("ha", AGENT_TYPE_LOCAL_HA)]},
        unique_id="bench_services",
    )
    schedule = AsyncMock()
    with patch.object(AgentBenchmarker, "async_schedule_benchmark", schedule):
        await setup_integration(hass, entry)
        schedule.reset_mock()
        yield entry, schedule
        assert await hass.config_entries.async_unload(entry.entry_id)


async def test_run_benchmark_schedules_agent(
    hass: HomeAssistant, benchmark_entry: tuple[MockConfigEntry, AsyncMock]
) -> None:
    """run_benchmark schedules the matching agent's benchmark."""
    entry, schedule = benchmark_entry

    await _call(hass, SERVICE_RUN_BENCHMARK, {"agent_id": "ol"})

    schedule.assert_awaited_once()
    assert schedule.await_args.args[0] == "ol"
    assert entry.runtime_data.benchmarker.get_profile("ol") is not None


async def test_run_benchmark_unknown_agent(
    hass: HomeAssistant, benchmark_entry: tuple[MockConfigEntry, AsyncMock]
) -> None:
    """An agent id that no loaded entry has raises unknown_agent."""
    _entry, schedule = benchmark_entry

    with pytest.raises(ServiceValidationError) as exc_info:
        await _call(hass, SERVICE_RUN_BENCHMARK, {"agent_id": "nope"})

    assert exc_info.value.translation_key == "unknown_agent"
    assert exc_info.value.translation_placeholders == {"agent_id": "nope"}
    schedule.assert_not_awaited()


async def test_run_benchmark_rejects_local_ha_agent(
    hass: HomeAssistant, benchmark_entry: tuple[MockConfigEntry, AsyncMock]
) -> None:
    """LOCAL_HA (and WEB_SEARCH) agents cannot be benchmarked."""
    _entry, schedule = benchmark_entry

    with pytest.raises(ServiceValidationError) as exc_info:
        await _call(hass, SERVICE_RUN_BENCHMARK, {"agent_id": "ha"})

    assert exc_info.value.translation_key == "benchmark_not_supported"
    schedule.assert_not_awaited()


# ---------------------------------------------------------------------------
# clear_preferences
# ---------------------------------------------------------------------------


async def test_clear_preferences_empties_memory(
    hass: HomeAssistant, loaded_entry: MockConfigEntry
) -> None:
    """clear_preferences removes every stored preference."""
    memory = loaded_entry.runtime_data.preference_memory
    await memory.upsert("news_source", "BBC", "source", confidence=1.0)

    await _call(hass, SERVICE_CLEAR_PREFERENCES, {})

    assert memory.all_entries() == []


async def test_clear_preferences_store_failure(
    hass: HomeAssistant, loaded_entry: MockConfigEntry
) -> None:
    """A storage error becomes a translated HomeAssistantError."""
    memory = loaded_entry.runtime_data.preference_memory
    with (
        patch.object(memory, "clear", AsyncMock(side_effect=OSError("disk full"))),
        pytest.raises(HomeAssistantError) as exc_info,
    ):
        await _call(hass, SERVICE_CLEAR_PREFERENCES, {})

    assert not isinstance(exc_info.value, ServiceValidationError)
    assert exc_info.value.translation_key == "preference_store_failed"


# ---------------------------------------------------------------------------
# manage_preference
# ---------------------------------------------------------------------------


async def test_manage_preference_add(hass: HomeAssistant, loaded_entry: MockConfigEntry) -> None:
    """Adding stores a confirmed preference and fires the learned event."""
    events = async_capture_events(hass, EVENT_PREFERENCE_LEARNED)

    await _call(
        hass,
        SERVICE_MANAGE_PREFERENCE,
        {"action": "add", "key": "home_city", "value": "Leeds", "category": "location"},
    )

    stored = loaded_entry.runtime_data.preference_memory.get("home_city")
    assert stored is not None
    assert (stored.value, stored.category, stored.confirmed) == ("Leeds", "location", True)
    assert len(events) == 1
    assert events[0].data["action"] == "add"


async def test_manage_preference_add_defaults_category(
    hass: HomeAssistant, loaded_entry: MockConfigEntry
) -> None:
    """Without a category the preference is stored as a source preference."""
    await _call(hass, SERVICE_MANAGE_PREFERENCE, {"action": "add", "key": "k", "value": "v"})

    stored = loaded_entry.runtime_data.preference_memory.get("k")
    assert stored is not None
    assert stored.category == "source"


@pytest.mark.parametrize("action", ["add", "edit"])
async def test_manage_preference_requires_value(
    hass: HomeAssistant, loaded_entry: MockConfigEntry, action: str
) -> None:
    """add and edit without a value raise value_required."""
    with pytest.raises(ServiceValidationError) as exc_info:
        await _call(hass, SERVICE_MANAGE_PREFERENCE, {"action": action, "key": "k"})

    assert exc_info.value.translation_key == "value_required"
    assert exc_info.value.translation_placeholders == {"action": action}


async def test_manage_preference_edit_existing(
    hass: HomeAssistant, loaded_entry: MockConfigEntry
) -> None:
    """Editing an existing preference replaces its value."""
    memory = loaded_entry.runtime_data.preference_memory
    await memory.upsert("news_source", "BBC", "source", confidence=0.5)

    await _call(
        hass, SERVICE_MANAGE_PREFERENCE, {"action": "edit", "key": "news_source", "value": "ITV"}
    )

    stored = memory.get("news_source")
    assert stored is not None
    assert stored.value == "ITV"


@pytest.mark.parametrize(
    "data",
    [{"action": "edit", "key": "missing", "value": "x"}, {"action": "remove", "key": "missing"}],
)
async def test_manage_preference_unknown_key(
    hass: HomeAssistant, loaded_entry: MockConfigEntry, data: dict[str, str]
) -> None:
    """edit and remove of a key that does not exist raise unknown_preference."""
    with pytest.raises(ServiceValidationError) as exc_info:
        await _call(hass, SERVICE_MANAGE_PREFERENCE, data)

    assert exc_info.value.translation_key == "unknown_preference"
    assert exc_info.value.translation_placeholders == {"key": "missing"}


async def test_manage_preference_remove(hass: HomeAssistant, loaded_entry: MockConfigEntry) -> None:
    """Removing deletes the preference and fires no learned event."""
    memory = loaded_entry.runtime_data.preference_memory
    await memory.upsert("news_source", "BBC", "source", confidence=1.0)
    events = async_capture_events(hass, EVENT_PREFERENCE_LEARNED)

    await _call(hass, SERVICE_MANAGE_PREFERENCE, {"action": "remove", "key": "news_source"})

    assert memory.get("news_source") is None
    assert events == []


async def test_manage_preference_store_failure(
    hass: HomeAssistant, loaded_entry: MockConfigEntry
) -> None:
    """A HomeAssistantError from the store is re-raised with a translation key."""
    memory = loaded_entry.runtime_data.preference_memory
    with (
        patch.object(memory, "upsert", AsyncMock(side_effect=HomeAssistantError("boom"))),
        pytest.raises(HomeAssistantError) as exc_info,
    ):
        await _call(hass, SERVICE_MANAGE_PREFERENCE, {"action": "add", "key": "k", "value": "v"})

    assert exc_info.value.translation_key == "preference_store_failed"


# ---------------------------------------------------------------------------
# Translations: the exception-translations rule
# ---------------------------------------------------------------------------


def test_every_exception_key_is_translated() -> None:
    """Every translation key raised in services.py exists in strings.json and en.json."""
    source = (_COMPONENT_DIR / "services.py").read_text(encoding="utf-8")
    keys = set(re.findall(r'_validation_error\(\s*"(\w+)"', source))
    keys |= set(re.findall(r'translation_key="(\w+)"', source))
    assert keys >= {"not_loaded", "unknown_agent", "preference_store_failed"}

    for name in ("strings.json", "translations/en.json"):
        exceptions = json.loads((_COMPONENT_DIR / name).read_text(encoding="utf-8"))["exceptions"]
        assert keys <= exceptions.keys(), name
