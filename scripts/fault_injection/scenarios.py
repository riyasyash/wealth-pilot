from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class FaultScenario:
    name: str
    description: str
    transient: bool
    failures_before_success: int | None
    logical_requests: int = 1
    recovery_after_open: bool = False
    failure_scope: str = "attempt"


SCENARIOS = [
    FaultScenario(
        name="transient_recovery",
        description="Provider fails twice, then recovers",
        transient=True,
        failures_before_success=2,
    ),
    FaultScenario(
        name="persistent_outage",
        description="Provider remains unavailable",
        transient=True,
        failures_before_success=None,
        logical_requests=5,
        failure_scope="request",
    ),
    FaultScenario(
        name="rate_limit",
        description="Provider returns transient rate-limit errors",
        transient=True,
        failures_before_success=2,
    ),
    FaultScenario(
        name="timeout",
        description="Provider times out before recovering",
        transient=True,
        failures_before_success=2,
    ),
    FaultScenario(
        name="circuit_recovery",
        description="Provider outage triggers the breaker, then recovers",
        transient=True,
        failures_before_success=3,
        logical_requests=5,
        recovery_after_open=True,
        failure_scope="request",
    ),
    FaultScenario(
        name="permanent_error",
        description="Provider returns a non-transient error",
        transient=False,
        failures_before_success=None,
    ),
]


class InjectedProviderError(Exception):
    def __init__(self, message: str, *, transient: bool):
        super().__init__(message)
        self.transient = transient


def make_provider_error(scenario: FaultScenario) -> InjectedProviderError:
    labels = {
        "rate_limit": "Injected HTTP 429 rate limit",
        "timeout": "Injected provider timeout",
        "persistent_outage": "Injected HTTP 503 service unavailable",
        "transient_recovery": "Injected HTTP 503 service unavailable",
        "circuit_recovery": "Injected HTTP 503 service unavailable",
        "permanent_error": "Injected HTTP 400 invalid request",
    }

    return InjectedProviderError(
        labels[scenario.name],
        transient=scenario.transient,
    )
