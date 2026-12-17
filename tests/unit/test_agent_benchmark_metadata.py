"""Ollama model metadata discovery tolerates missing or unusable parameter sizes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, patch

import pytest

from custom_components.neuralbridge.agent_benchmark import AgentBenchmarker
from custom_components.neuralbridge.const import AGENT_TYPE_OLLAMA

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

_CONFIG = {
    "id": "agent-1",
    "agent_type": AGENT_TYPE_OLLAMA,
    "agent_name": "Ollama Agent",
    "ollama_url": "http://localhost:11434",
    "ollama_model": "llama3",
    "timeout": 30,
}


@pytest.mark.parametrize(
    "parameter_size", [None, ["7B"], {"value": 7}], ids=["none", "list", "dict"]
)
async def test_unusable_parameter_size_leaves_count_unset(
    hass: HomeAssistant, parameter_size: Any
) -> None:
    """Other metadata is still recorded and saved when parameter_size is absent or odd."""
    benchmarker = AgentBenchmarker(hass)
    benchmarker.ensure_profile(_CONFIG)
    details: dict[str, Any] = {"family": "llama"}
    if parameter_size is not None:
        details["parameter_size"] = parameter_size
    client = AsyncMock()
    client.async_show_model = AsyncMock(
        return_value={"details": details, "modelinfo": {"general.context_length": 8192}}
    )

    with (
        patch.object(benchmarker, "_get_ollama_client", return_value=client),
        patch.object(benchmarker, "async_save", new_callable=AsyncMock) as save,
    ):
        await benchmarker.async_run_metadata("agent-1", _CONFIG)

    profile = benchmarker.get_profile("agent-1")
    assert profile is not None
    assert profile.parameter_count_billions is None
    assert profile.model_family == "llama"
    assert profile.context_window == 8192
    save.assert_awaited_once()
