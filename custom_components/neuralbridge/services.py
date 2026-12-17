"""Register and handle the NeuralBridge actions (services).

The actions are registered once in ``async_setup`` and stay registered while
Home Assistant runs; each call resolves the currently loaded config entries.
Invalid input raises :class:`ServiceValidationError` and store failures raise
:class:`HomeAssistantError`, both with translated messages.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import voluptuous as vol
from homeassistant.core import HomeAssistant, ServiceCall, callback
from homeassistant.exceptions import HomeAssistantError, ServiceValidationError
from homeassistant.helpers import config_validation as cv

from .const import (
    AGENT_TYPE_LOCAL_HA,
    AGENT_TYPE_WEB_SEARCH,
    CONF_AGENT_TYPE,
    CONF_AGENTS,
    DOMAIN,
    EVENT_PREFERENCE_LEARNED,
    SERVICE_CLEAR_CONVERSATION,
    SERVICE_CLEAR_PREFERENCES,
    SERVICE_MANAGE_PREFERENCE,
    SERVICE_RUN_BENCHMARK,
)
from .preference_memory import (
    PREF_CATEGORY_FORMAT,
    PREF_CATEGORY_LOCATION,
    PREF_CATEGORY_SOURCE,
)
from .runtime_data import merged_config

if TYPE_CHECKING:
    from collections.abc import Awaitable

    from .runtime_data import NeuralBridgeData

_LOGGER = logging.getLogger(__name__)

ATTR_ACTION = "action"
ATTR_AGENT_ID = "agent_id"
ATTR_CATEGORY = "category"
ATTR_CONVERSATION_ID = "conversation_id"
ATTR_KEY = "key"
ATTR_VALUE = "value"

ACTION_ADD = "add"
ACTION_EDIT = "edit"
ACTION_REMOVE = "remove"

_UNBENCHMARKABLE_TYPES = frozenset({AGENT_TYPE_LOCAL_HA, AGENT_TYPE_WEB_SEARCH})

CLEAR_CONVERSATION_SCHEMA = vol.Schema({vol.Required(ATTR_CONVERSATION_ID): cv.string})
RUN_BENCHMARK_SCHEMA = vol.Schema({vol.Required(ATTR_AGENT_ID): cv.string})
CLEAR_PREFERENCES_SCHEMA = vol.Schema({})
MANAGE_PREFERENCE_SCHEMA = vol.Schema(
    {
        vol.Required(ATTR_ACTION): vol.In([ACTION_ADD, ACTION_EDIT, ACTION_REMOVE]),
        vol.Required(ATTR_KEY): cv.string,
        vol.Optional(ATTR_VALUE): cv.string,
        vol.Optional(ATTR_CATEGORY): vol.In(
            [PREF_CATEGORY_SOURCE, PREF_CATEGORY_LOCATION, PREF_CATEGORY_FORMAT]
        ),
    }
)


@callback
def async_setup_services(hass: HomeAssistant) -> None:
    """Register every NeuralBridge action on the ``neuralbridge`` domain.

    Args:
        hass: Home Assistant instance.
    """
    hass.services.async_register(
        DOMAIN, SERVICE_CLEAR_CONVERSATION, _async_clear_conversation, CLEAR_CONVERSATION_SCHEMA
    )
    hass.services.async_register(
        DOMAIN, SERVICE_RUN_BENCHMARK, _async_run_benchmark, RUN_BENCHMARK_SCHEMA
    )
    hass.services.async_register(
        DOMAIN, SERVICE_CLEAR_PREFERENCES, _async_clear_preferences, CLEAR_PREFERENCES_SCHEMA
    )
    hass.services.async_register(
        DOMAIN, SERVICE_MANAGE_PREFERENCE, _async_manage_preference, MANAGE_PREFERENCE_SCHEMA
    )


def _validation_error(translation_key: str, **placeholders: str) -> ServiceValidationError:
    """Build a translated :class:`ServiceValidationError`."""
    return ServiceValidationError(
        translation_domain=DOMAIN,
        translation_key=translation_key,
        translation_placeholders=placeholders or None,
    )


def _loaded_runtime_data(hass: HomeAssistant) -> list[tuple[dict[str, Any], NeuralBridgeData]]:
    """Return ``(merged config, runtime data)`` for every loaded entry.

    Raises:
        ServiceValidationError: When no NeuralBridge entry is loaded.
    """
    entries = hass.config_entries.async_loaded_entries(DOMAIN)
    if not entries:
        raise _validation_error("not_loaded")
    return [(merged_config(entry), entry.runtime_data) for entry in entries]


async def _store_call[T](awaitable: Awaitable[T]) -> T:
    """Await a preference-store operation, translating storage failures.

    Raises:
        HomeAssistantError: When the store cannot be read or written.
    """
    try:
        return await awaitable
    except (HomeAssistantError, OSError) as err:
        raise HomeAssistantError(
            translation_domain=DOMAIN, translation_key="preference_store_failed"
        ) from err


async def _async_clear_conversation(call: ServiceCall) -> None:
    """Clear one conversation's session history in every loaded entry."""
    conversation_id: str = call.data[ATTR_CONVERSATION_ID]
    for _config, data in _loaded_runtime_data(call.hass):
        data.session_memory.clear_session(conversation_id)
    _LOGGER.debug("Cleared conversation session (%d chars id)", len(conversation_id))


async def _async_run_benchmark(call: ServiceCall) -> None:
    """Schedule a benchmark run for the agent with the given id.

    Raises:
        ServiceValidationError: When no loaded entry has the agent, or the agent's
            type cannot be benchmarked.
    """
    agent_id: str = call.data[ATTR_AGENT_ID]
    targets = [
        (data, agent)
        for config, data in _loaded_runtime_data(call.hass)
        for agent in config.get(CONF_AGENTS, [])
        if agent.get("id") == agent_id
    ]
    if not targets:
        raise _validation_error("unknown_agent", agent_id=agent_id)
    for data, agent in targets:
        if agent.get(CONF_AGENT_TYPE) in _UNBENCHMARKABLE_TYPES:
            raise _validation_error("benchmark_not_supported", agent_id=agent_id)
        data.benchmarker.ensure_profile(agent)
        await data.benchmarker.async_schedule_benchmark(agent_id, agent)
    _LOGGER.debug("run_benchmark scheduled for agent_id=%s", agent_id)


async def _async_clear_preferences(call: ServiceCall) -> None:
    """Remove every stored preference in every loaded entry."""
    for _config, data in _loaded_runtime_data(call.hass):
        removed = await _store_call(data.preference_memory.clear())
        _LOGGER.info("Cleared %d preference(s)", removed)


async def _async_manage_preference(call: ServiceCall) -> None:
    """Add, edit or remove one preference in every loaded entry.

    Raises:
        ServiceValidationError: ``value`` missing for add/edit, or the key does
            not exist for edit/remove.
    """
    action: str = call.data[ATTR_ACTION]
    key: str = call.data[ATTR_KEY]
    value: str | None = call.data.get(ATTR_VALUE)
    category: str = call.data.get(ATTR_CATEGORY, PREF_CATEGORY_SOURCE)
    if action != ACTION_REMOVE and not value:
        raise _validation_error("value_required", action=action)

    memories = [data.preference_memory for _config, data in _loaded_runtime_data(call.hass)]
    if action != ACTION_ADD and all(pm.get(key) is None for pm in memories):
        raise _validation_error("unknown_preference", key=key)

    for pm in memories:
        if action == ACTION_REMOVE:
            await _store_call(pm.reject(key))
            continue
        await _store_call(pm.upsert(key, str(value), category, confidence=1.0, confirmed=True))
        call.hass.bus.async_fire(
            EVENT_PREFERENCE_LEARNED,
            {"key": key, "value": value, "category": category, "action": action},
        )
    _LOGGER.debug("manage_preference: action=%s", action)
