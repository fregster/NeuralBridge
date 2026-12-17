"""Platinum ``inject-websession``: every HTTP client uses Home Assistant's shared session.

Two kinds of check:

* A source scan proving no module in the integration builds its own
  ``aiohttp.ClientSession`` (or closes one it does not own).
* Behavioural checks that each place which builds a client hands it the session
  from ``async_get_clientsession(hass)``.  ``aioclient_mock`` replaces that shared
  session, so a request that reaches the mock proves the shared session was used.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from homeassistant.components.conversation import ConversationInput
from homeassistant.core import Context
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.neuralbridge.agent_benchmark import AgentBenchmarker
from custom_components.neuralbridge.const import (
    AGENT_TYPE_OLLAMA,
    AGENT_TYPE_WEB_SEARCH,
    CONF_AGENT_NAME,
    CONF_AGENT_TYPE,
    CONF_AGENTS,
    CONF_OLLAMA_MODEL,
    CONF_OLLAMA_URL,
    CONF_SEARCH_API_KEY,
    CONF_SEARCH_PROVIDER,
    CONF_TIMEOUT,
    DOMAIN,
    SEARCH_PROVIDER_BRAVE,
)
from custom_components.neuralbridge.conversation import NeuralBridgeAgent
from custom_components.neuralbridge.router_backends import OllamaRouterBackend

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant
    from pytest_homeassistant_custom_component.test_util.aiohttp import AiohttpClientMocker

_PACKAGE = Path(__file__).resolve().parents[2] / "custom_components" / "neuralbridge"
_OLLAMA_URL = "http://ollama.test:11434"
_BRAVE_URL = "https://api.search.brave.com/res/v1/web/search"


def _ollama_config(agent_id: str = "ollama-1") -> dict[str, Any]:
    """Return a minimal direct-Ollama agent config."""
    return {
        "id": agent_id,
        CONF_AGENT_TYPE: AGENT_TYPE_OLLAMA,
        CONF_AGENT_NAME: "Direct Ollama",
        CONF_OLLAMA_URL: _OLLAMA_URL,
        CONF_OLLAMA_MODEL: "llama3",
        CONF_TIMEOUT: 5,
    }


def _input(text: str = "Hello") -> ConversationInput:
    """Return a minimal ConversationInput."""
    return ConversationInput(
        text=text,
        context=Context(),
        conversation_id=None,
        device_id=None,
        language="en",
        satellite_id=None,
        agent_id=None,
    )


def _agent(hass: HomeAssistant) -> NeuralBridgeAgent:
    """Return a NeuralBridgeAgent with an empty agent list."""
    return NeuralBridgeAgent(hass, MockConfigEntry(domain=DOMAIN, data={CONF_AGENTS: []}))


# ---------------------------------------------------------------------------
# Source scan
# ---------------------------------------------------------------------------


def test_no_hand_made_client_session_in_package() -> None:
    """No integration module constructs ``aiohttp.ClientSession`` itself."""
    pattern = re.compile(r"\bClientSession\s*\(")
    offenders = [
        f"{path.relative_to(_PACKAGE)}:{lineno}"
        for path in sorted(_PACKAGE.rglob("*.py"))
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if pattern.search(line)
    ]
    assert offenders == []


def test_package_never_closes_a_session() -> None:
    """Nothing in the integration closes an HTTP session (HA owns the shared one)."""
    pattern = re.compile(r"(session|client|provider)\w*\.close\(", re.IGNORECASE)
    offenders = [
        f"{path.relative_to(_PACKAGE)}:{lineno}"
        for path in sorted(_PACKAGE.rglob("*.py"))
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if pattern.search(line)
    ]
    assert offenders == []


# ---------------------------------------------------------------------------
# Construction sites receive the shared session
# ---------------------------------------------------------------------------


async def test_llm_proxy_ollama_client_uses_shared_session(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    """The direct-Ollama agent path calls Ollama through HA's shared session.

    The client is built once per agent and reused on the next request.
    """
    aioclient_mock.post(f"{_OLLAMA_URL}/api/chat", json={"message": {"content": "Hi there"}})
    agent = _agent(hass)

    first = await agent._llm_proxy._process_ollama(_ollama_config(), _input())
    client = agent._ollama_clients["ollama-1"]
    second = await agent._llm_proxy._process_ollama(_ollama_config(), _input())

    assert first is not None
    assert second is not None
    assert agent._ollama_clients["ollama-1"] is client
    assert client._session is async_get_clientsession(hass)
    assert aioclient_mock.call_count == 2


async def test_ollama_router_backend_uses_shared_session(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    """The Ollama router backend builds its cached client on HA's shared session."""
    aioclient_mock.post(f"{_OLLAMA_URL}/api/generate", json={"response": '{"local_ha": true}'})
    clients: dict[str, Any] = {}
    backend = OllamaRouterBackend(hass, clients)

    first = await backend.call(_ollama_config("router-1"), "classify")
    second = await backend.call(_ollama_config("router-1"), "classify")

    assert first == second == '{"local_ha": true}'
    assert list(clients) == ["router-1"]
    assert clients["router-1"]._session is async_get_clientsession(hass)
    assert aioclient_mock.call_count == 2


async def test_router_engine_wires_hass_into_ollama_backend(hass: HomeAssistant) -> None:
    """RouterEngine shares the agent's client cache and hass with its Ollama backend."""
    agent = _agent(hass)
    backend = agent._router._ollama_backend
    assert backend._hass is hass
    assert backend._ollama_clients is agent._ollama_clients


async def test_benchmark_probe_client_uses_shared_session(hass: HomeAssistant) -> None:
    """Benchmark probe clients are built on HA's shared session."""
    benchmarker = AgentBenchmarker(hass)
    client = benchmarker._get_ollama_client("ollama-1", _ollama_config())
    assert client is not None
    assert client._session is async_get_clientsession(hass)


async def test_pipeline_web_search_client_uses_shared_session(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    """The web-search pipeline path queries Brave through HA's shared session."""
    aioclient_mock.get(
        _BRAVE_URL,
        json={"web": {"results": [{"title": "T", "url": "https://e.test", "description": "D"}]}},
    )
    agent = _agent(hass)
    config = {
        "id": "ws-1",
        CONF_AGENT_TYPE: AGENT_TYPE_WEB_SEARCH,
        CONF_AGENT_NAME: "Web",
        CONF_SEARCH_PROVIDER: SEARCH_PROVIDER_BRAVE,
        CONF_SEARCH_API_KEY: "key",
    }

    result = await agent._pipeline._process_with_web_search(config, _input("news"))

    assert result is not None
    provider: Any = agent._web_search_clients["ws-1"]._provider
    assert provider._session is async_get_clientsession(hass)
    assert aioclient_mock.call_count == 1
    _method, _url, _data, headers = aioclient_mock.mock_calls[0]
    assert headers["User-Agent"] == "NeuralBridge/1.0"
