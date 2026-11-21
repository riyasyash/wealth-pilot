from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from app.core.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerOpenError,
)
from scripts.fault_injection.scenarios import (
    FaultScenario,
    InjectedProviderError,
    SCENARIOS,
    make_provider_error,
)

MAX_ATTEMPTS = 3
FAILURE_THRESHOLD = 3
RECOVERY_TIMEOUT_SECONDS = 30.0

# Deterministic latency model. These are assumptions for simulation,
# not measurements from a live provider.
SIMULATED_PROVIDER_LATENCY_MS = 100.0
RETRY_BACKOFF_MS = (2_000.0, 4_000.0)


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@dataclass
class RequestResult:
    success: bool
    attempts: int
    modeled_latency_ms: float
    error_type: str | None = None
    circuit_rejected: bool = False


class FaultInjector:
    def __init__(self, scenario: FaultScenario):
        self.scenario = scenario
        self.provider_calls = 0
        self.logical_request_number = 0

    def begin_request(self) -> None:
        self.logical_request_number += 1

    def call(self) -> str:
        self.provider_calls += 1

        if self.scenario.failure_scope == "request":
            should_fail = (
                self.scenario.failures_before_success is None
                or self.logical_request_number <= self.scenario.failures_before_success
            )
        else:
            should_fail = (
                self.scenario.failures_before_success is None
                or self.provider_calls <= self.scenario.failures_before_success
            )

        if should_fail:
            raise make_provider_error(self.scenario)

        return "provider response"


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0

    ordered = sorted(values)
    index = max(0, math.ceil(p * len(ordered)) - 1)
    return round(ordered[index], 2)


def summarize(results: list[RequestResult]) -> dict[str, Any]:
    total = len(results)
    successes = sum(result.success for result in results)
    failures = total - successes
    latencies = [result.modeled_latency_ms for result in results]

    return {
        "logical_requests": total,
        "successes": successes,
        "failures": failures,
        "success_rate": round(successes / total, 4) if total else 0.0,
        "error_rate": round(failures / total, 4) if total else 0.0,
        "provider_attempts": sum(result.attempts for result in results),
        "retries": sum(max(0, result.attempts - 1) for result in results),
        "circuit_breaker_rejections": sum(
            result.circuit_rejected for result in results
        ),
        "fallback_calls": 0,
        "fallback_rate": 0.0,
        "modeled_latency_ms": {
            "avg": round(sum(latencies) / total, 2) if total else 0.0,
            "p95": percentile(latencies, 0.95),
            "max": round(max(latencies), 2) if latencies else 0.0,
        },
    }


def execute_request(
    injector: FaultInjector,
    *,
    max_attempts: int,
    breaker: CircuitBreaker | None,
) -> RequestResult:
    injector.begin_request()
    attempts = 0

    def invoke_with_retries() -> str:
        nonlocal attempts

        for attempt in range(1, max_attempts + 1):
            attempts = attempt

            try:
                return injector.call()
            except InjectedProviderError as exc:
                if not exc.transient or attempt == max_attempts:
                    raise

        raise RuntimeError("Unreachable retry state")

    try:
        if breaker is None:
            invoke_with_retries()
        else:
            # Matches production: retries execute inside breaker.call().
            breaker.call(invoke_with_retries)

        success = True
        error_type = None
        circuit_rejected = False

    except CircuitBreakerOpenError as exc:
        success = False
        error_type = type(exc).__name__
        circuit_rejected = True
        attempts = 0

    except Exception as exc:
        success = False
        error_type = type(exc).__name__
        circuit_rejected = False

    # Model provider time and retry backoff without sleeping.
    provider_time = attempts * SIMULATED_PROVIDER_LATENCY_MS
    retry_count = max(0, attempts - 1)
    backoff_time = sum(RETRY_BACKOFF_MS[:retry_count])
    modeled_latency = provider_time + backoff_time

    return RequestResult(
        success=success,
        attempts=attempts,
        modeled_latency_ms=modeled_latency,
        error_type=error_type,
        circuit_rejected=circuit_rejected,
    )


def run_policy(
    scenario: FaultScenario,
    *,
    hardened: bool,
) -> dict[str, Any]:
    injector = FaultInjector(scenario)
    clock = FakeClock()
    breaker = None

    if hardened:
        breaker = CircuitBreaker(
            failure_threshold=FAILURE_THRESHOLD,
            recovery_timeout=RECOVERY_TIMEOUT_SECONDS,
            is_failure=lambda exc: (
                isinstance(exc, InjectedProviderError) and exc.transient
            ),
            clock=clock,
        )

    results: list[RequestResult] = []

    for _ in range(scenario.logical_requests):
        # Simulate provider recovery after the breaker cooldown.
        if (
            hardened
            and scenario.recovery_after_open
            and breaker is not None
            and breaker.state.value == "open"
        ):
            clock.advance(RECOVERY_TIMEOUT_SECONDS)

        result = execute_request(
            injector,
            max_attempts=MAX_ATTEMPTS if hardened else 1,
            breaker=breaker,
        )
        results.append(result)

    summary = summarize(results)
    summary["provider_calls"] = injector.provider_calls
    summary["final_circuit_state"] = (
        breaker.state.value if breaker is not None else "disabled"
    )

    return summary


def run_scenario(scenario: FaultScenario) -> dict[str, Any]:
    return {
        "scenario": scenario.name,
        "description": scenario.description,
        "baseline": run_policy(scenario, hardened=False),
        "hardened": run_policy(scenario, hardened=True),
    }


def run_all_scenarios() -> dict[str, Any]:
    return {
        "harness": {
            "max_attempts": MAX_ATTEMPTS,
            "failure_threshold": FAILURE_THRESHOLD,
            "recovery_timeout_seconds": RECOVERY_TIMEOUT_SECONDS,
            "fallback_implemented": False,
            "latency_model": {
                "type": "deterministic_simulation",
                "provider_call_ms": SIMULATED_PROVIDER_LATENCY_MS,
                "retry_backoff_ms": list(RETRY_BACKOFF_MS),
                "includes_live_provider_measurements": False,
                "description": (
                    "Modeled latency = provider call time + retry backoff. "
                    "Circuit-breaker rejections add no provider latency. "
                    "Values are assumptions, not production measurements."
                ),
            },
            "note": (
                "Fault injection uses deterministic synthetic provider "
                "errors. No live LLM provider is called."
            ),
        },
        "scenarios": [run_scenario(scenario) for scenario in SCENARIOS],
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_all_scenarios(), indent=2))
