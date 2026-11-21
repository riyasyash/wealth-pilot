import pytest

from app.core.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerOpenError,
    CircuitState,
)


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class TransientError(Exception):
    pass


class PermanentError(Exception):
    pass


def make_breaker(clock):
    return CircuitBreaker(
        failure_threshold=2,
        recovery_timeout=10,
        is_failure=lambda exc: isinstance(exc, TransientError),
        clock=clock,
    )


def test_starts_closed():
    breaker = make_breaker(FakeClock())

    assert breaker.state == CircuitState.CLOSED


def test_opens_after_failure_threshold():
    breaker = make_breaker(FakeClock())

    for _ in range(2):
        with pytest.raises(TransientError):
            breaker.call(lambda: (_ for _ in ()).throw(TransientError()))

    assert breaker.state == CircuitState.OPEN


def test_open_circuit_fails_fast():
    breaker = make_breaker(FakeClock())

    for _ in range(2):
        with pytest.raises(TransientError):
            breaker.call(lambda: (_ for _ in ()).throw(TransientError()))

    with pytest.raises(CircuitBreakerOpenError):
        breaker.call(lambda: "should not execute")


def test_open_transitions_to_half_open_after_timeout():
    clock = FakeClock()
    breaker = make_breaker(clock)

    for _ in range(2):
        with pytest.raises(TransientError):
            breaker.call(lambda: (_ for _ in ()).throw(TransientError()))

    clock.advance(10)

    assert breaker.state == CircuitState.HALF_OPEN


def test_successful_probe_closes_circuit():
    clock = FakeClock()
    breaker = make_breaker(clock)

    for _ in range(2):
        with pytest.raises(TransientError):
            breaker.call(lambda: (_ for _ in ()).throw(TransientError()))

    clock.advance(10)

    assert breaker.call(lambda: "healthy") == "healthy"
    assert breaker.state == CircuitState.CLOSED
    assert breaker.failure_count == 0


def test_failed_probe_reopens_circuit():
    clock = FakeClock()
    breaker = make_breaker(clock)

    for _ in range(2):
        with pytest.raises(TransientError):
            breaker.call(lambda: (_ for _ in ()).throw(TransientError()))

    clock.advance(10)

    with pytest.raises(TransientError):
        breaker.call(lambda: (_ for _ in ()).throw(TransientError()))

    assert breaker.state == CircuitState.OPEN


def test_permanent_error_does_not_trip_circuit():
    breaker = make_breaker(FakeClock())

    with pytest.raises(PermanentError):
        breaker.call(lambda: (_ for _ in ()).throw(PermanentError()))

    assert breaker.state == CircuitState.CLOSED
    assert breaker.failure_count == 0
