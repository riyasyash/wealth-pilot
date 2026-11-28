from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock, current_thread
from types import SimpleNamespace

import litellm
import pytest

from app.core.config import LLMConfig
from app.core.llm import LLMClient, LLMClientError


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class FakeObservation:
    def update(self, **kwargs):
        pass


def make_response():
    return SimpleNamespace(
        model="test-model",
        usage=SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=40,
        ),
        _hidden_params={"response_cost": 0.001},
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="Underwriting analysis complete.",
                    tool_calls=None,
                    reasoning_content=None,
                ),
                finish_reason="stop",
            )
        ],
    )


def make_transient_error():
    return litellm.ServiceUnavailableError(
        "Injected provider unavailable",
        "test-provider",
        "test-model",
    )


def make_client():
    client = LLMClient(
        LLMConfig(
            model="test-model",
            temperature=0,
            max_tokens=500,
            timeout=30,
        )
    )

    # Keep the real Tenacity retry implementation, but avoid waiting
    # between attempts during deterministic tests.
    client._call_provider.retry.sleep = lambda _: None

    return client


def install_observability_fakes(monkeypatch):
    @contextmanager
    def fake_observation(**kwargs):
        yield FakeObservation()

    monkeypatch.setattr(
        "app.core.llm.start_observation",
        fake_observation,
    )


def test_production_client_retries_transient_provider_errors(monkeypatch):
    client = make_client()
    install_observability_fakes(monkeypatch)

    provider_calls = 0
    recorded_metrics = []

    def fake_provider(**kwargs):
        nonlocal provider_calls
        provider_calls += 1

        if provider_calls <= 2:
            raise make_transient_error()

        return make_response()

    monkeypatch.setattr(
        "app.core.llm.litellm.completion",
        fake_provider,
    )
    monkeypatch.setattr(
        "app.core.llm.record_llm_metric",
        lambda **kwargs: recorded_metrics.append(kwargs),
    )

    result = client.complete(
        messages=[{"role": "user", "content": "Assess this application"}]
    )

    assert result.content == "Underwriting analysis complete."
    assert provider_calls == 3

    assert recorded_metrics[-1]["success"] is True
    assert recorded_metrics[-1]["attempts"] == 3


def test_production_client_does_not_retry_permanent_errors(monkeypatch):
    client = make_client()
    install_observability_fakes(monkeypatch)

    provider_calls = 0

    def fake_provider(**kwargs):
        nonlocal provider_calls
        provider_calls += 1
        raise ValueError("Invalid provider request")

    monkeypatch.setattr(
        "app.core.llm.litellm.completion",
        fake_provider,
    )

    with pytest.raises(LLMClientError) as exc_info:
        client.complete(
            messages=[{"role": "user", "content": "Assess this application"}]
        )

    assert provider_calls == 1
    assert exc_info.value.attempts == 1
    assert exc_info.value.retryable is False


def test_production_circuit_opens_after_three_failed_logical_requests(
    monkeypatch,
):
    client = make_client()
    install_observability_fakes(monkeypatch)

    provider_calls = 0
    recorded_metrics = []

    def fake_provider(**kwargs):
        nonlocal provider_calls
        provider_calls += 1
        raise make_transient_error()

    monkeypatch.setattr(
        "app.core.llm.litellm.completion",
        fake_provider,
    )
    monkeypatch.setattr(
        "app.core.llm.record_llm_metric",
        lambda **kwargs: recorded_metrics.append(kwargs),
    )

    # Each logical request exhausts all three Tenacity attempts.
    for _ in range(3):
        with pytest.raises(LLMClientError) as exc_info:
            client.complete(
                messages=[{"role": "user", "content": "Assess this application"}]
            )

        assert exc_info.value.attempts == 3

    assert provider_calls == 9
    assert client.circuit_breaker.state.value == "open"

    # An open circuit must reject the next request without calling the provider.
    with pytest.raises(LLMClientError) as exc_info:
        client.complete(
            messages=[{"role": "user", "content": "Assess this application"}]
        )

    assert exc_info.value.provider_error_type == "CircuitBreakerOpenError"
    assert exc_info.value.attempts == 0
    assert provider_calls == 9

    assert recorded_metrics[-1]["success"] is False
    assert recorded_metrics[-1]["attempts"] == 0
    assert recorded_metrics[-1]["circuit_breaker_rejected"] is True


def test_production_circuit_recovers_after_half_open_probe(monkeypatch):
    client = make_client()
    install_observability_fakes(monkeypatch)

    clock = FakeClock()
    client.circuit_breaker._clock = clock

    provider_calls = 0

    def fake_provider(**kwargs):
        nonlocal provider_calls
        provider_calls += 1

        if provider_calls <= 9:
            raise make_transient_error()

        return make_response()

    monkeypatch.setattr(
        "app.core.llm.litellm.completion",
        fake_provider,
    )

    # Three failed logical requests open the production circuit.
    for _ in range(3):
        with pytest.raises(LLMClientError):
            client.complete(
                messages=[{"role": "user", "content": "Assess this application"}]
            )

    assert provider_calls == 9
    assert client.circuit_breaker.state.value == "open"

    # Advance the injected clock beyond the production recovery interval.
    clock.advance(30)

    # The next request is admitted as the half-open probe.
    result = client.complete(
        messages=[{"role": "user", "content": "Assess this application"}]
    )

    assert result.content == "Underwriting analysis complete."
    assert provider_calls == 10
    assert client.circuit_breaker.state.value == "closed"


def test_concurrent_requests_keep_retry_attempt_counts_isolated(monkeypatch):
    client = make_client()
    install_observability_fakes(monkeypatch)

    barrier = Barrier(2)
    lock = Lock()
    calls_by_thread = {}
    metrics_by_thread = {}

    def fake_provider(**kwargs):
        name = current_thread().name

        with lock:
            calls_by_thread[name] = calls_by_thread.get(name, 0) + 1
            attempt = calls_by_thread[name]

        if attempt == 1:
            barrier.wait(timeout=5)
            raise make_transient_error()

        # The first worker succeeds on attempt 2.
        # The second worker succeeds on attempt 3.
        if name.endswith("_1") and attempt == 2:
            raise make_transient_error()

        return make_response()

    def record_metric(**kwargs):
        with lock:
            metrics_by_thread[current_thread().name] = kwargs

    monkeypatch.setattr(
        "app.core.llm.litellm.completion",
        fake_provider,
    )
    monkeypatch.setattr(
        "app.core.llm.record_llm_metric",
        record_metric,
    )

    with ThreadPoolExecutor(
        max_workers=2,
        thread_name_prefix="llm-test",
    ) as executor:
        futures = [
            executor.submit(
                client.complete,
                messages=[{"role": "user", "content": "Assess application"}],
            )
            for _ in range(2)
        ]

        results = [future.result(timeout=10) for future in futures]

    assert all(
        result.content == "Underwriting analysis complete." for result in results
    )

    assert metrics_by_thread["llm-test_0"]["attempts"] == 2
    assert metrics_by_thread["llm-test_1"]["attempts"] == 3


def make_fallback_client():
    client = LLMClient(
        LLMConfig(model="primary-model", fallback_model="secondary-model")
    )
    client._call_provider.retry.sleep = lambda _: None
    client._fallback_client._call_provider.retry.sleep = lambda _: None
    return client


def test_llm_fallback_used_when_primary_fails_transiently(monkeypatch):
    client = make_fallback_client()
    install_observability_fakes(monkeypatch)
    models = []
    metrics = []

    def fake_provider(**kwargs):
        models.append(kwargs["model"])
        if kwargs["model"] == "primary-model":
            raise make_transient_error()
        return make_response()

    monkeypatch.setattr("app.core.llm.litellm.completion", fake_provider)
    monkeypatch.setattr(
        "app.core.llm.record_llm_metric", lambda **kw: metrics.append(kw)
    )

    result = client.complete(messages=[{"role": "user", "content": "x"}])

    assert result.used_fallback is True
    assert models[-1] == "secondary-model"
    assert metrics[-1]["fallback_used"] is True
    assert metrics[-1]["success"] is True


def test_llm_fallback_not_used_for_permanent_errors(monkeypatch):
    client = make_fallback_client()
    install_observability_fakes(monkeypatch)
    models = []

    def fake_provider(**kwargs):
        models.append(kwargs["model"])
        raise ValueError("bad request")

    monkeypatch.setattr("app.core.llm.litellm.completion", fake_provider)

    with pytest.raises(LLMClientError):
        client.complete(messages=[{"role": "user", "content": "x"}])

    assert models == ["primary-model"]


def test_llm_no_fallback_flag_on_primary_success(monkeypatch):
    client = make_fallback_client()
    install_observability_fakes(monkeypatch)
    monkeypatch.setattr(
        "app.core.llm.litellm.completion", lambda **kw: make_response()
    )
    result = client.complete(messages=[{"role": "user", "content": "x"}])
    assert result.used_fallback is False
