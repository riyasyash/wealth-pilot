import threading
import time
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

    def _acquire_permission(self) -> None:
        with self._lock:
            self._refresh_state()

            if self._state == CircuitState.OPEN:
                elapsed = self._clock() - (self._opened_at or self._clock())
                remaining = self.recovery_timeout - elapsed
                raise CircuitBreakerOpenError(remaining)

            if self._state == CircuitState.HALF_OPEN:
                if self._probe_in_flight:
                    raise CircuitBreakerOpenError(self.recovery_timeout)

                self._probe_in_flight = True

    def _record_success(self) -> None:
        with self._lock:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._opened_at = None
            self._probe_in_flight = False

    def _record_failure(self, exc: BaseException) -> None:
        with self._lock:
            was_half_open = self._state == CircuitState.HALF_OPEN
            self._probe_in_flight = False

            if not self.is_failure(exc):
                # A permanent error indicates that the provider responded.
                if was_half_open:
                    self._state = CircuitState.CLOSED
                    self._failure_count = 0
                    self._opened_at = None
                return

            self._failure_count += 1

            if was_half_open or self._failure_count >= self.failure_threshold:
                self._state = CircuitState.OPEN
                self._opened_at = self._clock()

    def call(self, operation: Callable[[], T]) -> T:
        self._acquire_permission()

        try:
            result = operation()
        except BaseException as exc:
            self._record_failure(exc)
            raise

        self._record_success()
        return result
