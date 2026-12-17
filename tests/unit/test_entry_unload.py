"""Unloading an entry leaves no background work behind (config-entry-unloading).

The integration is loaded for real; benchmark work is started the same ways
production starts it (setup scheduling and the options flow "run benchmarks
now" step) and must be cancelled when the entry unloads.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, patch

import pytest
from homeassistant.config_entries import ConfigEntryState
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.neuralbridge.agent_benchmark import AgentBenchmarker
from custom_components.neuralbridge.benchmark_host_classifier import (
    HOST_GROUP_LOCAL,
    BenchmarkHostClassifier,
)
from custom_components.neuralbridge.const import (
    AGENT_TYPE_INTEGRATED,
    CONF_AGENT_NAME,
    CONF_AGENT_TYPE,
    CONF_AGENTS,
    CONF_BENCHMARK_WARM_UP_DELAY,
    CONF_PRIORITY,
    DOMAIN,
)
from tests.conftest import setup_integration

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from homeassistant.core import HomeAssistant

_AGENT: dict[str, Any] = {
    "id": "llm-1",
    CONF_AGENT_TYPE: AGENT_TYPE_INTEGRATED,
    CONF_AGENT_NAME: "LLM",
    CONF_PRIORITY: 10,
}


class _BlockingRun:
    """Stand-in for async_run_benchmark that blocks until cancelled."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.cancelled = False

    async def __call__(self, _self: AgentBenchmarker, *_args: Any) -> None:
        self.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise


@pytest.fixture
async def blocking_run(
    hass: HomeAssistant, enable_custom_integrations: None
) -> AsyncGenerator[_BlockingRun]:
    """Patch benchmark runs to block, and host classification to stay offline."""
    run = _BlockingRun()
    with (
        patch.object(AgentBenchmarker, "async_run_benchmark", run),
        patch.object(
            BenchmarkHostClassifier, "classify_agent", AsyncMock(return_value=HOST_GROUP_LOCAL)
        ),
    ):
        yield run


def _entry(warm_up_delay: int) -> MockConfigEntry:
    """Return an entry with one benchmarkable agent."""
    return MockConfigEntry(
        domain=DOMAIN,
        data={CONF_AGENTS: [dict(_AGENT)], CONF_BENCHMARK_WARM_UP_DELAY: warm_up_delay},
        unique_id="unload_test",
    )


async def _unload_and_assert_clean(hass: HomeAssistant, entry: MockConfigEntry) -> None:
    """Unload *entry* and assert no task created through it is still alive."""
    tasks = set(entry._background_tasks)
    benchmarker = entry.runtime_data.benchmarker

    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)

    assert entry.state is ConfigEntryState.NOT_LOADED
    assert entry._background_tasks == set()
    assert all(task.done() for task in tasks)
    assert benchmarker._pending_tasks == {}


async def test_setup_benchmark_is_an_entry_background_task(
    hass: HomeAssistant, blocking_run: _BlockingRun
) -> None:
    """The warm-up task scheduled at setup is owned by the entry."""
    entry = _entry(warm_up_delay=3600)
    await setup_integration(hass, entry)

    pending = entry.runtime_data.benchmarker._pending_tasks
    assert set(pending) == {"llm-1"}
    assert pending["llm-1"] in entry._background_tasks

    await _unload_and_assert_clean(hass, entry)
    assert not blocking_run.started.is_set()


async def test_unload_cancels_benchmark_in_flight(
    hass: HomeAssistant, blocking_run: _BlockingRun
) -> None:
    """A benchmark that is running when the entry unloads is cancelled."""
    entry = _entry(warm_up_delay=0)
    await setup_integration(hass, entry)
    await asyncio.wait_for(blocking_run.started.wait(), timeout=5)

    await _unload_and_assert_clean(hass, entry)

    assert blocking_run.cancelled


async def test_unload_cancels_options_flow_benchmark(
    hass: HomeAssistant, blocking_run: _BlockingRun
) -> None:
    """A run started from the options flow is tied to the entry and cancelled on unload."""
    entry = _entry(warm_up_delay=3600)
    await setup_integration(hass, entry)
    flow = await hass.config_entries.options.async_init(entry.entry_id)

    result = await hass.config_entries.options.async_configure(
        flow["flow_id"], {"next_step_id": "run_benchmarks_now"}
    )
    await asyncio.wait_for(blocking_run.started.wait(), timeout=5)

    assert result["step_id"] == "run_benchmarks_now"
    await _unload_and_assert_clean(hass, entry)
    assert blocking_run.cancelled
    hass.config_entries.options.async_abort(flow["flow_id"])
