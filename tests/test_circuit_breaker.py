import threading

import pytest

from app.core.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerOpenError,
    CircuitState,
)


class FakeClock:
    def __init__(self, initial=100.0):
        self.now = initial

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


def fail_with(error):
    raise error


def open_breaker(breaker):
    for _ in range(2):
        with pytest.raises(TransientError):
            breaker.call(lambda: fail_with(TransientError()))


def test_starts_closed():
    breaker = make_breaker(FakeClock())

    assert breaker.state == CircuitState.CLOSED


def test_opens_after_failure_threshold():
    breaker = make_breaker(FakeClock())

    open_breaker(breaker)

    assert breaker.state == CircuitState.OPEN


def test_open_circuit_fails_fast():
    breaker = make_breaker(FakeClock())
    open_breaker(breaker)

    with pytest.raises(CircuitBreakerOpenError):
        breaker.call(lambda: "should not execute")


def test_open_transitions_to_half_open_after_timeout():
    clock = FakeClock()
    breaker = make_breaker(clock)
    open_breaker(breaker)

    clock.advance(10)

    assert breaker.state == CircuitState.HALF_OPEN


def test_successful_probe_closes_circuit():
    clock = FakeClock()
    breaker = make_breaker(clock)
    open_breaker(breaker)

    clock.advance(10)

    assert breaker.call(lambda: "healthy") == "healthy"
    assert breaker.state == CircuitState.CLOSED
    assert breaker.failure_count == 0


def test_failed_probe_reopens_circuit():
    clock = FakeClock()
    breaker = make_breaker(clock)
    open_breaker(breaker)

    clock.advance(10)

    with pytest.raises(TransientError):
        breaker.call(lambda: fail_with(TransientError()))

    assert breaker.state == CircuitState.OPEN


def test_permanent_error_does_not_trip_circuit():
    breaker = make_breaker(FakeClock())

    with pytest.raises(PermanentError):
        breaker.call(lambda: fail_with(PermanentError()))

    assert breaker.state == CircuitState.CLOSED
    assert breaker.failure_count == 0


def test_in_flight_success_cannot_close_newly_opened_circuit():
    breaker = make_breaker(FakeClock())

    request_started = threading.Event()
    release_request = threading.Event()
    request_errors = []

    def slow_success():
        request_started.set()
        assert release_request.wait(timeout=2)
        return "success"

    def run_slow_request():
        try:
            breaker.call(slow_success)
        except Exception as exc:
            request_errors.append(exc)

    thread = threading.Thread(target=run_slow_request)
    thread.start()

    assert request_started.wait(timeout=2)

    # Two other requests fail while the first request is still in flight.
    for _ in range(2):
        with pytest.raises(TransientError):
            breaker.call(lambda: fail_with(TransientError()))

    assert breaker.state == CircuitState.OPEN

    # The earlier successful request must not close the newly opened circuit.
    release_request.set()
    thread.join(timeout=2)

    assert not thread.is_alive()
    assert request_errors == []
    assert breaker.state == CircuitState.OPEN


def test_only_one_half_open_probe_is_admitted():
    clock = FakeClock()
    breaker = make_breaker(clock)
    open_breaker(breaker)

    clock.advance(10)

    probe_started = threading.Event()
    release_probe = threading.Event()
    probe_errors = []

    def slow_probe():
        probe_started.set()
        assert release_probe.wait(timeout=2)
        return "healthy"

    def run_probe():
        try:
            breaker.call(slow_probe)
        except Exception as exc:
            probe_errors.append(exc)

    thread = threading.Thread(target=run_probe)
    thread.start()

    assert probe_started.wait(timeout=2)

    # A concurrent request must not be admitted as a second probe.
    with pytest.raises(CircuitBreakerOpenError):
        breaker.call(lambda: "second probe")

    release_probe.set()
    thread.join(timeout=2)

    assert not thread.is_alive()
    assert probe_errors == []
    assert breaker.state == CircuitState.CLOSED


def test_probe_failure_reopens_circuit():
    clock = FakeClock()
    breaker = make_breaker(clock)
    open_breaker(breaker)

    clock.advance(10)

    with pytest.raises(TransientError):
        breaker.call(lambda: fail_with(TransientError()))

    assert breaker.state == CircuitState.OPEN

    with pytest.raises(CircuitBreakerOpenError):
        breaker.call(lambda: "should not execute")


def test_zero_clock_timestamp_calculates_retry_after_correctly():
    clock = FakeClock(initial=0.0)
    breaker = make_breaker(clock)
    open_breaker(breaker)

    clock.advance(3)

    with pytest.raises(CircuitBreakerOpenError) as exc_info:
        breaker.call(lambda: "should not execute")

    assert exc_info.value.retry_after_seconds == pytest.approx(7.0)


def test_keyboard_interrupt_does_not_count_as_provider_failure():
    breaker = make_breaker(FakeClock())

    with pytest.raises(KeyboardInterrupt):
        breaker.call(lambda: fail_with(KeyboardInterrupt()))

    assert breaker.state == CircuitState.CLOSED
    assert breaker.failure_count == 0


def test_keyboard_interrupt_releases_half_open_probe():
    clock = FakeClock()
    breaker = make_breaker(clock)
    open_breaker(breaker)

    clock.advance(10)

    with pytest.raises(KeyboardInterrupt):
        breaker.call(lambda: fail_with(KeyboardInterrupt()))

    assert breaker.state == CircuitState.HALF_OPEN

    # The probe permission was released, so another probe can be admitted.
    assert breaker.call(lambda: "healthy") == "healthy"
    assert breaker.state == CircuitState.CLOSED
