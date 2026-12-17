"""The circuit breaker logs once when an agent goes down and once when it recovers."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
from unittest.mock import patch

from custom_components.neuralbridge.circuit_breaker import CircuitBreaker

if TYPE_CHECKING:
    import pytest

_LOGGER_NAME = "custom_components.neuralbridge.circuit_breaker"
_MONOTONIC = "custom_components.neuralbridge.circuit_breaker.time.monotonic"


def _records(caplog: pytest.LogCaptureFixture, level: int) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == _LOGGER_NAME and r.levelno == level]


def _trip(breaker: CircuitBreaker, agent_id: str = "a1") -> None:
    for _ in range(3):
        breaker.record_failure(agent_id)


def test_trip_warns_once_and_retrips_quietly(caplog: pytest.LogCaptureFixture) -> None:
    """A failed half-open retry re-trips the circuit without a second warning."""
    caplog.set_level(logging.DEBUG, logger=_LOGGER_NAME)
    breaker = CircuitBreaker(failure_threshold=3, cooldown_seconds=10)

    with patch(_MONOTONIC, return_value=100.0):
        _trip(breaker)
    with patch(_MONOTONIC, return_value=200.0):
        assert breaker.is_open("a1") is False  # cooldown expired: half-open
        assert breaker.is_open("a1") is False  # still half-open: logged only once
        breaker.record_failure("a1")  # the trial call fails: re-open at once
        assert breaker.is_open("a1") is True

    warnings = _records(caplog, logging.WARNING)
    assert len(warnings) == 1
    assert "a1" in warnings[0]
    assert _records(caplog, logging.INFO) == []
    debug = _records(caplog, logging.DEBUG)
    assert sum("cooldown expired" in m for m in debug) == 1
    assert any("re-opened" in m for m in debug)


def test_recovery_logged_once_at_info(caplog: pytest.LogCaptureFixture) -> None:
    """The first success after a trip logs INFO once; later successes are silent."""
    caplog.set_level(logging.DEBUG, logger=_LOGGER_NAME)
    breaker = CircuitBreaker(failure_threshold=3, cooldown_seconds=10)
    _trip(breaker)

    breaker.record_success("a1")
    breaker.record_success("a1")

    infos = _records(caplog, logging.INFO)
    assert len(infos) == 1
    assert "a1" in infos[0]
    assert breaker.get_state("a1").reported_down is False


def test_success_without_trip_is_silent(caplog: pytest.LogCaptureFixture) -> None:
    """Failures below the threshold followed by a success log nothing."""
    caplog.set_level(logging.DEBUG, logger=_LOGGER_NAME)
    breaker = CircuitBreaker(failure_threshold=3)

    breaker.record_failure("a1")
    breaker.record_success("a1")
    breaker.record_success("unknown")

    assert _records(caplog, logging.INFO) == []
    assert _records(caplog, logging.WARNING) == []
    assert breaker.get_state("a1").failure_count == 0


def test_down_again_after_recovery_warns_again(caplog: pytest.LogCaptureFixture) -> None:
    """After a recovery, a new outage is a new event and warns again."""
    caplog.set_level(logging.DEBUG, logger=_LOGGER_NAME)
    breaker = CircuitBreaker(failure_threshold=3)

    _trip(breaker)
    breaker.record_success("a1")
    _trip(breaker)

    assert len(_records(caplog, logging.WARNING)) == 2
