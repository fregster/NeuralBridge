"""Fixtures for the real-Home-Assistant integration test tier.

Everything here runs against the real ``hass`` fixture with the real
``conversation`` component loaded, so HA's own service schemas validate every
payload NeuralBridge sends. Direct HTTP (Ollama, Brave) is faked with
``aioclient_mock``. Never mock ``hass.services.async_call`` in this tier.
"""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest
from homeassistant.components.conversation.const import DATA_COMPONENT
from homeassistant.config_entries import ConfigEntryState
from homeassistant.setup import async_setup_component
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.neuralbridge.const import CONF_AGENTS, CONF_MAX_RETRIES, DOMAIN
from custom_components.neuralbridge.ollama_client import OllamaClient
from custom_components.neuralbridge.providers.brave_answers import BraveAnswersProvider
from custom_components.neuralbridge.providers.brave_search import BraveSearchProvider

from .fake_llm import FakeLLMEntity, FakeLLMs

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from homeassistant.core import HomeAssistant
    from pytest_homeassistant_custom_component.test_util.aiohttp import AiohttpClientMocker

_INTEGRATION_DIR = Path(__file__).parent

# HA's own ``http`` component stores ``app["hass"]`` with a plain string key, which
# aiohttp >= 3.13 reports as NotAppKeyWarning. pytest runs with
# ``filterwarnings = error``, so ignore exactly that Home Assistant warning here.
_IGNORE_HA_HTTP_APPKEY = pytest.mark.filterwarnings(
    "ignore:It is recommended to use web.AppKey instances for keys"
    ":aiohttp.web_exceptions.NotAppKeyWarning"
)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Apply the narrowly scoped HA warning filter to integration tests only."""
    for item in items:
        if _INTEGRATION_DIR in item.path.parents:
            item.add_marker(_IGNORE_HA_HTTP_APPKEY)


@pytest.fixture(autouse=True)
def auto_enable_custom_integrations(enable_custom_integrations: None) -> None:
    """Let HA load custom_components/neuralbridge."""


@pytest.fixture
async def conversation_ready(hass: HomeAssistant) -> None:
    """Set up the real ``conversation`` component and its dependencies."""
    assert await async_setup_component(hass, "homeassistant", {})
    assert await async_setup_component(hass, "conversation", {})
    await hass.async_block_till_done()


@pytest.fixture
async def add_fake_llms(
    hass: HomeAssistant, conversation_ready: None
) -> Callable[..., Awaitable[FakeLLMs]]:
    """Return a coroutine that registers fake LLM conversation entities by name.

    The entities are added to the real ``conversation`` EntityComponent, so
    ``conversation.process`` finds them exactly as it finds an LLM
    integration's entity (entity_id ``conversation.<name>``).
    """
    registry = FakeLLMs()

    async def _add(*names: str) -> FakeLLMs:
        new = [FakeLLMEntity(name) for name in names]
        await hass.data[DATA_COMPONENT].async_add_entities(new)
        await hass.async_block_till_done()
        for entity in new:
            registry.entities[entity.entity_id] = entity
        return registry

    return _add


@pytest.fixture
async def direct_http(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> AsyncIterator[None]:
    """Route NeuralBridge's direct HTTP clients (Ollama, Brave) through ``aioclient_mock``.

    ``aioclient_mock`` already fakes HA's shared websession. Until P6.1 makes
    the clients use ``async_get_clientsession``, they build their own
    ``aiohttp.ClientSession`` in ``_get_session``; while that method exists it
    is pointed at a session bound to the same mocker. Afterwards this fixture
    patches nothing and the shared-session path is used unchanged.
    """
    session = aioclient_mock.create_session(hass.loop)
    with ExitStack() as stack:
        for client_cls in (OllamaClient, BraveSearchProvider, BraveAnswersProvider):
            if hasattr(client_cls, "_get_session"):
                stack.enter_context(patch.object(client_cls, "_get_session", return_value=session))
        yield
    await session.close()


@pytest.fixture
async def setup_neuralbridge(
    hass: HomeAssistant, conversation_ready: None
) -> AsyncIterator[Callable[..., Awaitable[MockConfigEntry]]]:
    """Return a factory that sets up a NeuralBridge entry from a list of agent dicts.

    Retries are off by default (``max_retries: 0``) so failover tests do not wait
    for back-off. Entries are unloaded at teardown so no background task
    outlives the test.
    """
    entries: list[MockConfigEntry] = []

    async def _setup(
        agents: list[dict[str, Any]], options: dict[str, Any] | None = None
    ) -> MockConfigEntry:
        entry = MockConfigEntry(
            domain=DOMAIN,
            title="NeuralBridge",
            data={CONF_AGENTS: agents},
            options={CONF_MAX_RETRIES: 0, **(options or {})},
            unique_id=f"neuralbridge_{len(entries)}",
        )
        entry.add_to_hass(hass)
        assert await hass.config_entries.async_setup(entry.entry_id)
        # No async_block_till_done() here: setup schedules benchmark warm-up tasks
        # with hass.async_create_task (60 s sleep), which block_till_done waits for.
        assert entry.state is ConfigEntryState.LOADED
        entries.append(entry)
        return entry

    yield _setup

    for entry in entries:
        if entry.state is ConfigEntryState.LOADED:
            assert await hass.config_entries.async_unload(entry.entry_id)
