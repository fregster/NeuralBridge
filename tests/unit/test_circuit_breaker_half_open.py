"""Half-open circuit: after cooldown one trial call decides between closed and re-opened."""

from __future__ import annotations

from unittest.mock import patch

from custom_components.neuralbridge.circuit_breaker import CircuitBreaker

_MONOTONIC = "custom_components.neuralbridge.circuit_breaker.time.monotonic"


def _tripped_breaker(threshold: int = 3, cooldown: int = 60) -> CircuitBreaker:
    breaker = CircuitBreaker(failure_threshold=threshold, cooldown_seconds=cooldown)
    with patch(_MONOTONIC, return_value=1000.0):
        for _ in range(threshold):
            breaker.record_failure("a1")
        assert breaker.is_open("a1") is True
    return breaker


def test_cooldown_expiry_allows_a_trial_call() -> None:
    breaker = _tripped_breaker()
    with patch(_MONOTONIC, return_value=1061.0):
        assert breaker.is_open("a1") is False
        # The outage is not forgotten: the circuit is half-open, not closed.
        assert breaker.get_state("a1").tripped is True


def test_failed_trial_reopens_immediately_for_a_full_cooldown() -> None:
    """One failure in half-open re-opens the circuit; no new run of threshold failures."""
    breaker = _tripped_breaker(threshold=3, cooldown=60)
    with patch(_MONOTONIC, return_value=1061.0):
        assert breaker.is_open("a1") is False
        breaker.record_failure("a1")
        assert breaker.is_open("a1") is True
        assert breaker.get_state("a1").trip_time == 1061.0
    with patch(_MONOTONIC, return_value=1120.0):
        assert breaker.is_open("a1") is True  # new cooldown counts from the re-trip
    with patch(_MONOTONIC, return_value=1122.0):
        assert breaker.is_open("a1") is False


def test_timed_out_trial_reopens_immediately() -> None:
    breaker = _tripped_breaker()
    with patch(_MONOTONIC, return_value=1061.0):
        breaker.record_timeout("a1")
        assert breaker.is_open("a1") is True


def test_failure_after_cooldown_reopens_even_without_is_open_check() -> None:
    """Re-opening depends on the clock, not on whether is_open() was called first."""
    breaker = _tripped_breaker()
    with patch(_MONOTONIC, return_value=1500.0):
        breaker.record_failure("a1")
        assert breaker.get_state("a1").trip_time == 1500.0
        assert breaker.is_open("a1") is True


def test_successful_trial_closes_the_circuit() -> None:
    breaker = _tripped_breaker(threshold=3)
    with patch(_MONOTONIC, return_value=1061.0):
        assert breaker.is_open("a1") is False
        breaker.record_success("a1")
        state = breaker.get_state("a1")
        assert state.tripped is False
        assert state.failure_count == 0
        # Closed again: it takes a full threshold of failures to re-open.
        breaker.record_failure("a1")
        breaker.record_failure("a1")
        assert breaker.is_open("a1") is False
        breaker.record_failure("a1")
        assert breaker.is_open("a1") is True


def test_failure_while_open_keeps_original_cooldown() -> None:
    """A failure recorded inside the cooldown (e.g. a concurrent call) does not extend it."""
    breaker = _tripped_breaker(cooldown=60)
    with patch(_MONOTONIC, return_value=1030.0):
        breaker.record_failure("a1")
        assert breaker.get_state("a1").trip_time == 1000.0
