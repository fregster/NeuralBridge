"""End-to-end: an AGENT_TYPE_WEB_SEARCH agent answers from Brave Search over HTTP."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .agent_configs import BRAVE_SEARCH_URL, web_search_agent
from .conversation_client import converse, speech

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from homeassistant.core import HomeAssistant
    from pytest_homeassistant_custom_component.test_util.aiohttp import AiohttpClientMocker

BRAVE_RESPONSE = {
    "web": {
        "results": [
            {
                "title": "Weather in London",
                "url": "https://weather.example/london",
                "description": "Light rain, 12 degrees.",
            }
        ]
    }
}


async def test_web_search_agent_answers_from_brave(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    direct_http: None,
    setup_neuralbridge: Callable[..., Awaitable[Any]],
) -> None:
    """The query goes to Brave with the API key and the result snippet is spoken."""
    aioclient_mock.get(BRAVE_SEARCH_URL, json=BRAVE_RESPONSE)
    await setup_neuralbridge([web_search_agent(1)])

    result = await converse(hass, "weather in London today")

    assert "Light rain, 12 degrees." in speech(result)
    assert len(aioclient_mock.mock_calls) == 1
    method, url, _data, headers = aioclient_mock.mock_calls[0]
    assert method == "GET"
    assert str(url).startswith(BRAVE_SEARCH_URL)
    assert "London" in url.query.get("q", "")
    assert headers["X-Subscription-Token"] == "test-brave-key"
