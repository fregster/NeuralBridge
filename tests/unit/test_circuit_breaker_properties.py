"""Stateful property tests (Hypothesis) for CircuitBreaker.

A rule-based state machine drives random sequences of failures, timeouts, successes,
checks, resets and clock advances across a few agents, and checks the breaker's
documented guarantees after every step.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule

from custom_components.neuralbridge.circuit_breaker import CircuitBreaker

pytestmark = pytest.mark.hypothesis

_AGENTS = st.sampled_from(["a", "b", "c"])


class CircuitBreakerMachine(RuleBasedStateMachine):
    """Model: consecutive failures per agent, and when each circuit tripped."""

    def __init__(self) -> None:
        super().__init__()
        self.now = 1_000.0
        self.clock = SimpleNamespace(monotonic=lambda: self.now)
        self._patch = patch("custom_components.neuralbridge.circuit_breaker.time", self.clock)
        self._patch.start()
        self.breaker = CircuitBreaker()
        self.threshold = 3
        self.cooldown = 60
        self.failures: dict[str, int] = {}
        self.tripped_at: dict[str, float] = {}

    def teardown(self) -> None:
        self._patch.stop()

    @initialize(threshold=st.integers(min_value=1, max_value=5), cooldown=st.integers(0, 120))
    def configure(self, threshold: int, cooldown: int) -> None:
        self.breaker = CircuitBreaker(failure_threshold=threshold, cooldown_seconds=cooldown)
        self.threshold = threshold
        self.cooldown = cooldown

    def _half_open(self, agent: str) -> bool:
        trip = self.tripped_at.get(agent)
        return trip is not None and self.now - trip > self.cooldown

    @rule(agent=_AGENTS, timeout=st.booleans())
    def fail(self, agent: str, timeout: bool) -> None:
        if timeout:
            self.breaker.record_timeout(agent)
        else:
            self.breaker.record_failure(agent)
        self.failures[agent] = self.failures.get(agent, 0) + 1
        if self._half_open(agent):
            self.tripped_at[agent] = self.now  # failed trial call: re-open at once
        elif self.failures[agent] >= self.threshold and agent not in self.tripped_at:
            self.tripped_at[agent] = self.now

    @rule(agent=_AGENTS)
    def succeed(self, agent: str) -> None:
        self.breaker.record_success(agent)
        self.failures.pop(agent, None)
        self.tripped_at.pop(agent, None)

    @rule(agent=_AGENTS)
    def check(self, agent: str) -> None:
        expected = agent in self.tripped_at and not self._half_open(agent)
        assert self.breaker.is_open(agent) is expected
        if expected:
            assert self.now - self.tripped_at[agent] <= self.cooldown

    @rule(seconds=st.floats(min_value=0, max_value=200, allow_nan=False))
    def advance(self, seconds: float) -> None:
        self.now += seconds

    @rule(agent=_AGENTS)
    def reset(self, agent: str) -> None:
        self.breaker.reset(agent)
        self.failures.pop(agent, None)
        self.tripped_at.pop(agent, None)

    @rule()
    def reset_all(self) -> None:
        self.breaker.reset_all()
        self.failures.clear()
        self.tripped_at.clear()

    @invariant()
    def state_matches_model(self) -> None:
        for agent in ("a", "b", "c"):
            state = self.breaker.get_state(agent)
            assert state.failure_count == self.failures.get(agent, 0)
            assert state.tripped is (agent in self.tripped_at)
            if state.tripped:
                assert state.failure_count >= self.threshold
                assert state.trip_time == self.tripped_at[agent]


TestCircuitBreakerStateMachine = CircuitBreakerMachine.TestCase


def test_threshold_failures_always_open_the_circuit() -> None:
    for threshold in range(1, 6):
        breaker = CircuitBreaker(failure_threshold=threshold, cooldown_seconds=60)
        for _ in range(threshold - 1):
            breaker.record_failure("x")
        assert breaker.is_open("x") is False
        breaker.record_failure("x")
        assert breaker.is_open("x") is True
