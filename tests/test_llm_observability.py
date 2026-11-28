from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from app.core.config import LLMConfig
from app.core.llm import LLMClient


class FakeObservation:
    def __init__(self, fail_update=False):
        self.updates = []
        self.fail_update = fail_update

    def update(self, **kwargs):
        if self.fail_update:
            raise RuntimeError("simulated telemetry failure")
        self.updates.append(kwargs)


def make_response(
    *,
    prompt_tokens=120,
    completion_tokens=45,
    cost=0.0025,
):
    return SimpleNamespace(
        model="test-model",
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        ),
        _hidden_params={"response_cost": cost},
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


def make_client():
    config = LLMConfig(
        model="test-model",
        temperature=0.2,
        max_tokens=500,
        timeout=30,
    )
    return LLMClient(config)


def test_llm_generation_records_model_usage_and_cost(monkeypatch):
    client = make_client()
    response = make_response()
    observation = FakeObservation()
    observation_args = {}

    @contextmanager
    def fake_start_observation(**kwargs):
        observation_args.update(kwargs)
        yield observation

    monkeypatch.setattr(
        "app.core.llm.start_observation",
        fake_start_observation,
    )
    monkeypatch.setattr(
        client,
        "_call_provider",
        lambda **kwargs: response,
    )

    result = client.complete(messages=[{"role": "user", "content": "test"}])

    assert result.prompt_tokens == 120
    assert result.completion_tokens == 45
    assert result.cost_usd == pytest.approx(0.0025)

    assert observation_args["name"] == "llm.completion"
    assert observation_args["as_type"] == "generation"
    assert observation_args["model"] == "openai/test-model"
    assert observation_args["model_parameters"]["temperature"] == 0.2

    assert observation.updates == [
        {
            "model": "test-model",
            "usage_details": {
                "input_tokens": 120,
                "output_tokens": 45,
            },
            "cost_details": {"total": 0.0025},
            "metadata": {
                "provider": "vercel_ai_gateway",
                "llm_client": "litellm_sdk",
                "llm_mode": client.config.llm_mode,
                "retry_count": 0,
                "fallback_used": False,
                "circuit_breaker_state": "closed",
            },
        }
    ]


def test_telemetry_update_failure_does_not_fail_llm_call(monkeypatch):
    client = make_client()
    response = make_response()
    observation = FakeObservation(fail_update=True)

    @contextmanager
    def fake_start_observation(**kwargs):
        yield observation

    monkeypatch.setattr(
        "app.core.llm.start_observation",
        fake_start_observation,
    )
    monkeypatch.setattr(
        client,
        "_call_provider",
        lambda **kwargs: response,
    )

    result = client.complete(messages=[{"role": "user", "content": "test"}])

    assert result.content == "Underwriting analysis complete."
    assert result.prompt_tokens == 120
    assert result.completion_tokens == 45
    assert result.cost_usd == pytest.approx(0.0025)


def test_missing_usage_and_cost_do_not_fail_llm_call(monkeypatch):
    client = make_client()
    response = make_response(
        prompt_tokens=None,
        completion_tokens=None,
        cost=None,
    )

    response.usage = None
    response._hidden_params = {}

    @contextmanager
    def fake_start_observation(**kwargs):
        yield None

    monkeypatch.setattr(
        "app.core.llm.start_observation",
        fake_start_observation,
    )
    monkeypatch.setattr(
        client,
        "_call_provider",
        lambda **kwargs: response,
    )
    monkeypatch.setattr(
        "app.core.llm.litellm.completion_cost",
        lambda **kwargs: None,
    )

    result = client.complete(messages=[{"role": "user", "content": "test"}])

    assert result.content == "Underwriting analysis complete."
    assert result.prompt_tokens is None
    assert result.completion_tokens is None
    assert result.cost_usd is None


def test_failed_llm_response_preserves_cost_source(monkeypatch):
    client = make_client()
    response = make_response()
    response.choices[0].message.content = ""

    recorded = []
    monkeypatch.setattr(
        "app.core.llm.record_llm_metric",
        lambda **kwargs: recorded.append(kwargs),
    )
    monkeypatch.setattr(
        client,
        "_call_provider",
        lambda **kwargs: response,
    )

    with pytest.raises(Exception):
        client.complete(messages=[{"role": "user", "content": "test"}])

    assert len(recorded) == 1
    assert recorded[0]["success"] is False
    assert recorded[0]["cost_usd"] == pytest.approx(0.0025)
    assert recorded[0]["cost_source"] == "litellm_reported"


def test_provider_error_preserves_cost_source_when_available(monkeypatch):
    client = make_client()
    response = make_response()

    recorded = []
    monkeypatch.setattr(
        "app.core.llm.record_llm_metric",
        lambda **kwargs: recorded.append(kwargs),
    )
    monkeypatch.setattr(
        client,
        "_call_provider",
        lambda **kwargs: response,
    )
    monkeypatch.setattr(
        "app.core.llm._parse_tool_calls",
        lambda message: (_ for _ in ()).throw(RuntimeError("parse failure")),
    )

    with pytest.raises(Exception):
        client.complete(messages=[{"role": "user", "content": "test"}])

    assert len(recorded) == 1
    assert recorded[0]["success"] is False
    assert recorded[0]["cost_usd"] == pytest.approx(0.0025)
    assert recorded[0]["cost_source"] == "litellm_reported"


def test_generation_records_degradation_metadata(monkeypatch):
    client = make_client()
    response = make_response()
    observation = FakeObservation()

    @contextmanager
    def fake_start_observation(**kwargs):
        yield observation

    monkeypatch.setattr(
        "app.core.llm.start_observation",
        fake_start_observation,
    )
    monkeypatch.setattr(
        client,
        "_call_provider",
        lambda **kwargs: response,
    )

    client.complete(messages=[{"role": "user", "content": "test"}])

    metadata_updates = [
        update["metadata"] for update in observation.updates if "metadata" in update
    ]

    assert metadata_updates == [
        {
            "provider": "vercel_ai_gateway",
            "llm_client": "litellm_sdk",
            "llm_mode": "direct",
            "retry_count": 0,
            "fallback_used": False,
            "circuit_breaker_state": "closed",
        }
    ]