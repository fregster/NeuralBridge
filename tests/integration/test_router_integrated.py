"""End-to-end: an integrated (HA conversation entity) router picks the processing agent.

This is the P0.1 production path: the router call goes through the REAL
``conversation.process`` service schema, which rejects ``conversation_id: None``.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from .agent_configs import integrated_agent, router_agent
from .conversation_client import converse, speech

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    import pytest
    from homeassistant.core import HomeAssistant

ROUTER = "conversation.router_llm"
GENERAL = "conversation.general_llm"
EXPERT = "conversation.expert_llm"


async def test_integrated_router_reorders_processing_agents(
    hass: HomeAssistant,
    add_fake_llms: Callable[..., Awaitable[Any]],
    setup_neuralbridge: Callable[..., Awaitable[Any]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The router's JSON decision is honoured: the suggested agent answers first."""
    llms = await add_fake_llms("router_llm", "general_llm", "expert_llm")
    llms[ROUTER].reply = json.dumps(
        {
            "local_ha": False,
            "complexity": 70,
            "web_search": False,
            "suggested_agent_order": ["Expert", "General"],
        }
    )
    llms[GENERAL].reply = "general answer"
    llms[EXPERT].reply = "expert answer"
    await setup_neuralbridge(
        [
            router_agent(ROUTER),
            integrated_agent(GENERAL, 1, "General"),
            integrated_agent(EXPERT, 2, "Expert"),
        ]
    )

    result = await converse(hass, "explain quantum tunnelling")

    assert speech(result) == "expert answer"
    assert len(llms[ROUTER].received) == 1
    assert llms[GENERAL].received == []
    assert "explain quantum tunnelling" in llms[EXPERT].received[-1].text
    assert "string value is None" not in caplog.text
    assert "returned no response" not in caplog.text
