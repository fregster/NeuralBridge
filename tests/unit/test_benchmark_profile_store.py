"""Unit tests for benchmark_profile_store: the BenchmarkProfileProtocol contract."""

from __future__ import annotations

from typing import Any

from custom_components.neuralbridge.agent_benchmark import AgentBenchmarker
from custom_components.neuralbridge.benchmark_models import BenchmarkProfile
from custom_components.neuralbridge.benchmark_profile_store import BenchmarkProfileProtocol

_METHODS = ("ensure_profile", "get_profile", "remove_profile", "cancel_pending")


class _InMemoryStore:
    """Smallest structural implementation of the protocol."""

    def __init__(self) -> None:
        self.profiles: dict[str, BenchmarkProfile] = {}
        self.cancelled: list[str] = []

    def ensure_profile(self, agent_config: dict[str, Any]) -> BenchmarkProfile:
        agent_id = agent_config["id"]
        return self.profiles.setdefault(
            agent_id, BenchmarkProfile(agent_id, agent_config.get("agent_name", ""), "x")
        )

    def get_profile(self, agent_id: str) -> BenchmarkProfile | None:
        return self.profiles.get(agent_id)

    def remove_profile(self, agent_id: str) -> None:
        self.cancel_pending(agent_id)
        self.profiles.pop(agent_id, None)

    def cancel_pending(self, agent_id: str) -> None:
        self.cancelled.append(agent_id)


class _Incomplete:
    def get_profile(self, agent_id: str) -> BenchmarkProfile | None:
        return None


def test_protocol_declares_the_four_operations() -> None:
    declared = {n for n in vars(BenchmarkProfileProtocol) if not n.startswith("_")}
    assert declared == set(_METHODS)


def test_runtime_check_accepts_structural_implementation() -> None:
    assert isinstance(_InMemoryStore(), BenchmarkProfileProtocol)


def test_runtime_check_rejects_partial_implementation() -> None:
    assert not isinstance(_Incomplete(), BenchmarkProfileProtocol)
    assert not isinstance(object(), BenchmarkProfileProtocol)


def test_agent_benchmarker_provides_every_operation() -> None:
    for name in _METHODS:
        assert callable(getattr(AgentBenchmarker, name, None)), name


def test_in_memory_store_honours_the_contract() -> None:
    store: BenchmarkProfileProtocol = _InMemoryStore()
    first = store.ensure_profile({"id": "a1", "agent_name": "A"})
    assert store.ensure_profile({"id": "a1"}) is first
    assert store.get_profile("a1") is first
    store.remove_profile("a1")
    assert store.get_profile("a1") is None
