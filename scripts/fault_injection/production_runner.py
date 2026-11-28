from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable
from types import SimpleNamespace

import litellm

from app.core.config import LLMConfig
from app.core.llm import LLMClient, LLMClientError
import app.core.llm as llm_module


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    logical_requests: int
    failure_mode: str
    failures_before_success: int | None = None
    fallback_model: str | None = None


SCENARIOS = (
    Scenario(
        name="transient_recovery",
        description="Two transient provider failures followed by recovery.",
        logical_requests=1,
        failure_mode="transient_then_success",
        failures_before_success=2,
    ),
    Scenario(
        name="persistent_outage",
        description="Provider remains unavailable; the production breaker opens.",
        logical_requests=5,
        failure_mode="persistent_transient",
    ),
    Scenario(
        name="circuit_recovery",
        description="Provider recovers after the breaker cooldown and half-open probe.",
        logical_requests=5,
        failure_mode="transient_then_success",
        failures_before_success=9,
    ),
    Scenario(
        name="provider_fallback",
        description=(
            "Primary model is persistently unavailable; hardened policy fails "
            "over to a configured secondary model and flags used_fallback."
        ),
        logical_requests=5,
        failure_mode="primary_down",
        fallback_model="fallback-model",
    ),
    Scenario(
        name="permanent_error",
        description="A non-transient provider error must not be retried.",
        logical_requests=1,
        failure_mode="permanent",
    ),
)


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeObservation:
    def update(self, **kwargs: Any) -> None:
        pass


class NoOpCircuitBreaker:
    """Baseline policy: no circuit admission or rejection."""

    state = type("State", (), {"value": "closed"})()

    def call(self, operation: Callable[[], Any]) -> Any:
        return operation()


@contextmanager
def fake_observation(**kwargs: Any):
    yield FakeObservation()


def _transient_error() -> Exception:
    return litellm.ServiceUnavailableError(
        "Injected provider unavailable",
        "test-provider",
        "test-model",
    )


def run_policy(scenario: Scenario, *, hardened: bool) -> dict[str, Any]:
    """Run the real LLMClient with deterministic provider/telemetry fakes.

    Hardened runs retain the production Tenacity retry decorator and production
    CircuitBreaker. Baseline runs use the same LLMClient response/error path but
    bypass retries and circuit breaking. No live provider or Langfuse service is
    contacted, and latency is intentionally not reported.
    """
    client = LLMClient(
        LLMConfig(
            model="test-model",
            temperature=0,
            max_tokens=128,
            timeout=5,
            fallback_model=scenario.fallback_model if hardened else None,
        )
    )
    clock = FakeClock()
    client.circuit_breaker._clock = clock

    provider_calls = 0
    metric_events: list[dict[str, Any]] = []

    def fake_provider(**kwargs: Any):
        nonlocal provider_calls
        provider_calls += 1

        if scenario.failure_mode == "permanent":
            raise ValueError("Injected permanent provider error")

        if scenario.failure_mode == "primary_down" and (
            kwargs.get("model") == "test-model"
        ):
            raise _transient_error()

        if scenario.failure_mode == "persistent_transient":
            raise _transient_error()

        if provider_calls <= (scenario.failures_before_success or 0):
            raise _transient_error()

        return SimpleNamespace(
            model="test-model",
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            _hidden_params={"response_cost": 0.001},
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="Deterministic test response",
                        tool_calls=None,
                    ),
                    finish_reason="stop",
                )
            ],
        )

    original_completion = llm_module.litellm.completion
    original_observation = llm_module.start_observation
    original_metric = llm_module.record_llm_metric
    original_call_provider = client._call_provider
    retry_controller = original_call_provider.retry
    original_sleep = retry_controller.sleep

    llm_module.litellm.completion = fake_provider
    llm_module.start_observation = fake_observation
    llm_module.record_llm_metric = lambda **event: metric_events.append(event)

    fallback_retry = (
        client._fallback_client._call_provider.retry
        if client._fallback_client
        else None
    )
    if hardened:
        retry_controller.sleep = lambda _: None
        if fallback_retry is not None:
            fallback_retry.sleep = lambda _: None
    else:
        client.circuit_breaker = NoOpCircuitBreaker()
        client._call_provider = lambda **kwargs: llm_module.litellm.completion(**kwargs)

    successes = 0
    failures = 0
    errors: list[str] = []

    try:
        for request_index in range(scenario.logical_requests):
            # Simulate provider recovery only after the production breaker has
            # opened and its configured cooldown has elapsed.
            if (
                hardened
                and scenario.name == "circuit_recovery"
                and client.circuit_breaker.state.value == "open"
            ):
                clock.advance(client.circuit_breaker.recovery_timeout)

            try:
                client.complete(
                    messages=[{"role": "user", "content": "Run reliability probe"}]
                )
                successes += 1
            except LLMClientError as exc:
                failures += 1
                errors.append(exc.provider_error_type or type(exc).__name__)

        retries = sum(max(0, int(event.get("attempts", 1)) - 1) for event in metric_events)
        rejections = sum(
            bool(event.get("circuit_breaker_rejected")) for event in metric_events
        )
        final_state = (
            client.circuit_breaker.state.value
            if hardened
            else "disabled"
        )
        total = scenario.logical_requests

        return {
            "logical_requests": total,
            "successes": successes,
            "failures": failures,
            "success_rate": round(successes / total, 4) if total else 0.0,
            "error_rate": round(failures / total, 4) if total else 0.0,
            "provider_calls": provider_calls,
            "provider_attempts": provider_calls,
            "retries": retries,
            "circuit_breaker_rejections": rejections,
            "fallback_used_count": sum(
                bool(event.get("fallback_used")) for event in metric_events
            ),
            "final_circuit_state": final_state,
            "error_types": errors,
        }
    finally:
        llm_module.litellm.completion = original_completion
        llm_module.start_observation = original_observation
        llm_module.record_llm_metric = original_metric
        retry_controller.sleep = original_sleep
        client._call_provider = original_call_provider


def run_scenario(scenario: Scenario) -> dict[str, Any]:
    return {
        "scenario": scenario.name,
        "description": scenario.description,
        "baseline": run_policy(scenario, hardened=False),
        "hardened": run_policy(scenario, hardened=True),
    }


def run_all_scenarios() -> dict[str, Any]:
    return {
        "harness": {
            "implementation": "production_llm_client_with_deterministic_fakes",
            "max_attempts": 3,
            "failure_threshold": 3,
            "recovery_timeout_seconds": 30.0,
            "llm_provider_fallback_implemented": True,
            "live_provider_calls": False,
            "latency_measurements_included": False,
            "limitations": [
                "Provider responses and failures are deterministic fakes.",
                "No live provider latency or availability is measured.",
                "Fallback scenario uses a fake secondary model, not a live one.",
            ],
        },
        "scenarios": [run_scenario(scenario) for scenario in SCENARIOS],
    }
