import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable, TypeVar

T = TypeVar("T")


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreakerOpenError(Exception):
    """Raised when the circuit breaker prevents a provider request."""

    def __init__(self, retry_after_seconds: float):
        self.retry_after_seconds = max(0.0, retry_after_seconds)
        super().__init__("LLM circuit breaker is open")


@dataclass(frozen=True)
class _Permission:
    """Admission token identifying the circuit state that admitted a call."""

    generation: int
    is_probe: bool = False


class CircuitBreaker:
    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        recovery_timeout: float = 30.0,
        is_failure: Callable[[BaseException], bool],
        clock: Callable[[], float] = time.monotonic,
    ):
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be at least 1")
        if recovery_timeout <= 0:
            raise ValueError("recovery_timeout must be positive")

        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.is_failure = is_failure
        self._clock = clock

        self._lock = threading.Lock()
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._opened_at: float | None = None
        self._probe_in_flight = False

        # Incremented whenever the circuit is opened or successfully closed.
        # Requests admitted under an older generation cannot mutate newer state.
        self._generation = 0

    @property
    def state(self) -> CircuitState:
        with self._lock:
            self._refresh_state()
            return self._state

    @property
    def failure_count(self) -> int:
        with self._lock:
            return self._failure_count

    def _refresh_state(self) -> None:
        if self._state != CircuitState.OPEN:
            return

        if self._opened_at is None:
            return

        elapsed = self._clock() - self._opened_at

        if elapsed >= self.recovery_timeout:
            self._state = CircuitState.HALF_OPEN

    def _acquire_permission(self) -> _Permission:
        with self._lock:
            self._refresh_state()

            if self._state == CircuitState.OPEN:
                # Do not use truthiness here: 0.0 is a valid clock value.
                assert self._opened_at is not None
                elapsed = self._clock() - self._opened_at
                remaining = self.recovery_timeout - elapsed
                raise CircuitBreakerOpenError(remaining)

            if self._state == CircuitState.HALF_OPEN:
                if self._probe_in_flight:
                    raise CircuitBreakerOpenError(self.recovery_timeout)

                self._probe_in_flight = True
                return _Permission(
                    generation=self._generation,
                    is_probe=True,
                )

            return _Permission(generation=self._generation)

    def _record_success(self, permission: _Permission) -> None:
        with self._lock:
            # Ignore completions from requests admitted before a state change.
            if permission.generation != self._generation:
                return

            if permission.is_probe:
                if self._state != CircuitState.HALF_OPEN or not self._probe_in_flight:
                    return

                self._state = CircuitState.CLOSED
                self._failure_count = 0
                self._opened_at = None
                self._probe_in_flight = False
                self._generation += 1
                return

            # Only a request admitted while the circuit was closed can reset
            # the closed-state consecutive failure count.
            if self._state == CircuitState.CLOSED:
                self._failure_count = 0

    def _record_failure(
        self,
        permission: _Permission,
        exc: BaseException,
    ) -> None:
        with self._lock:
            if permission.generation != self._generation:
                return

            if permission.is_probe:
                if self._state != CircuitState.HALF_OPEN or not self._probe_in_flight:
                    return

                self._probe_in_flight = False

                if not self.is_failure(exc):
                    # A permanent provider response proves the provider is
                    # reachable, so allow normal traffic again.
                    self._close_circuit()
                    return

                self._open_circuit()
                return

            # A normal request must never modify a half-open or open circuit.
            if self._state != CircuitState.CLOSED:
                return

            if not self.is_failure(exc):
                return

            self._failure_count += 1

            if self._failure_count >= self.failure_threshold:
                self._open_circuit()

    def _release_probe(self, permission: _Permission) -> None:
        """Release a probe if execution was interrupted by a BaseException."""
        if not permission.is_probe:
            return

        with self._lock:
            if (
                permission.generation == self._generation
                and self._state == CircuitState.HALF_OPEN
            ):
                self._probe_in_flight = False

    def _open_circuit(self) -> None:
        self._state = CircuitState.OPEN
        self._opened_at = self._clock()
        self._probe_in_flight = False
        self._generation += 1

    def _close_circuit(self) -> None:
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._opened_at = None
        self._probe_in_flight = False
        self._generation += 1

    def call(self, operation: Callable[[], T]) -> T:
        permission = self._acquire_permission()

        try:
            result = operation()
        except Exception as exc:
            self._record_failure(permission, exc)
            raise
        except BaseException:
            # Do not count process-level interruptions as provider failures,
            # but do release a half-open probe so it cannot remain stuck.
            self._release_probe(permission)
            raise

        self._record_success(permission)
        return result
