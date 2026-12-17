"""Circuit breaker for NeuralBridge agent failure tracking.

Tracks consecutive failures per agent and temporarily skips agents that have
exceeded the failure threshold, preventing timeout accumulation when a service
is known-down.

Logging follows Home Assistant's log-when-unavailable rule: one WARNING when an
agent's circuit first opens, one INFO when the agent next succeeds.  Re-opening
after a failed half-open trial call is logged at DEBUG only.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

_LOGGER = logging.getLogger(__name__)


@dataclass
class CircuitState:
    """Mutable state for a single agent's circuit breaker."""

    failure_count: int = 0
    tripped: bool = False
    trip_time: float = field(default_factory=float)
    reported_down: bool = False
    """True from the first trip until a success; keeps the logs to one line each way."""
    half_open_logged: bool = False
    """True once the current cooldown's expiry has been logged."""


class CircuitBreaker:
    """Circuit breaker that skips repeatedly-failing agents during cooldown.

    When an agent accumulates ``failure_threshold`` consecutive failures its
    circuit is *tripped* (open).  While open, ``is_open()`` returns True and
    callers should skip the agent.  After ``cooldown_seconds`` the circuit is
    *half-open*: ``is_open()`` returns False so a trial call can go through, but
    the trip is remembered.  If that trial call fails (or times out) the circuit
    re-opens at once for another full cooldown; it does not take another
    ``failure_threshold`` failures, so a dead agent costs the user at most one
    timeout per cooldown.  Calls are not counted, so concurrent callers in the
    half-open window may each try the agent.

    A successful call always closes the circuit and resets the failure count.
    """

    def __init__(
        self,
        failure_threshold: int = 3,
        cooldown_seconds: int = 60,
    ) -> None:
        """Initialize the circuit breaker.

        Args:
            failure_threshold: Consecutive failures before tripping (default 3).
            cooldown_seconds: Seconds to wait before allowing retry (default 60).
        """
        self._failure_threshold = failure_threshold
        self._cooldown = cooldown_seconds
        self._states: dict[str, CircuitState] = {}

    def is_open(self, agent_id: str) -> bool:
        """Return True if the circuit is tripped and the agent should be skipped.

        After the cooldown the circuit is half-open: this returns False so a
        trial call can proceed, and the outcome of that call closes or re-opens it.

        Args:
            agent_id: Unique identifier for the agent.

        Returns:
            True if the agent should be skipped, False otherwise.
        """
        state = self._states.get(agent_id)
        if state is None or not state.tripped:
            return False

        if not self._cooldown_expired(state):
            return True

        if not state.half_open_logged:
            state.half_open_logged = True
            _LOGGER.debug(
                "Circuit breaker cooldown expired for agent %s, allowing a trial", agent_id
            )
        return False

    def _cooldown_expired(self, state: CircuitState) -> bool:
        """Return True when a tripped circuit's cooldown has passed (half-open)."""
        return time.monotonic() - state.trip_time > self._cooldown

    def record_success(self, agent_id: str) -> None:
        """Record a successful agent call and reset the circuit state.

        Args:
            agent_id: Unique identifier for the agent.
        """
        state = self._states.get(agent_id)
        if state is None:
            return
        if state.reported_down:
            _LOGGER.info("Agent %s is available again; circuit breaker closed", agent_id)
        self._states[agent_id] = CircuitState()

    def record_failure(self, agent_id: str) -> None:
        """Record a failed agent call; trip the circuit if threshold is reached.

        A failure while half-open (the trial call) re-opens the circuit at once.

        Args:
            agent_id: Unique identifier for the agent.
        """
        state = self._states.setdefault(agent_id, CircuitState())
        state.failure_count += 1
        if state.tripped and self._cooldown_expired(state):
            state.trip_time = time.monotonic()
            state.half_open_logged = False
            _LOGGER.debug(
                "Trial call failed for agent %s; circuit re-opened for %d seconds",
                agent_id,
                self._cooldown,
            )
        elif state.failure_count >= self._failure_threshold and not state.tripped:
            state.tripped = True
            state.trip_time = time.monotonic()
            # A circuit only trips from closed, so this is always a new outage.
            state.reported_down = True
            _LOGGER.warning(
                "Circuit breaker tripped for agent %s after %d failures; will retry in %d seconds",
                agent_id,
                state.failure_count,
                self._cooldown,
            )

    def record_timeout(self, agent_id: str) -> None:
        """Record an agent timeout (treated identically to a failure).

        Args:
            agent_id: Unique identifier for the agent.
        """
        self.record_failure(agent_id)

    def get_state(self, agent_id: str) -> CircuitState:
        """Return the current circuit state for an agent.

        Args:
            agent_id: Unique identifier for the agent.

        Returns:
            The CircuitState for the agent (default state if not seen before).
        """
        return self._states.get(agent_id, CircuitState())

    def reset(self, agent_id: str) -> None:
        """Manually reset the circuit state for a single agent.

        Args:
            agent_id: Unique identifier for the agent.
        """
        self._states.pop(agent_id, None)

    def reset_all(self) -> None:
        """Manually reset all circuit states."""
        self._states.clear()
