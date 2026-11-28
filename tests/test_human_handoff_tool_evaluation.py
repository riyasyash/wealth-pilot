from types import SimpleNamespace

import pytest

from app.core.llm import LLMClientError
from scripts.run_human_handoff_tool_evaluation import (
    RecordingLLM,
    RecordingRegistry,
    build_report,
)


class FakeClient:
    def __init__(self, outcome):
        self.config = SimpleNamespace(model="google/gemini-2.5-flash-lite")
        self.outcome = outcome

    def complete(self, messages, **kwargs):
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def successful_response(tool_calls=()):
    return SimpleNamespace(
        model="google/gemini-2.5-flash-lite",
        tool_calls=tool_calls,
        finish_reason="tool_calls" if tool_calls else "stop",
        prompt_tokens=20,
        completion_tokens=5,
    )


def test_recording_llm_retries_one_transient_failure(monkeypatch):
    first = FakeClient(
        LLMClientError(
            "temporary provider failure",
            model="google/gemini-2.5-flash-lite",
            provider_error_type="InternalServerError",
            status_code=500,
            attempts=3,
            retryable=True,
        )
    )
    second = FakeClient(successful_response())
    monkeypatch.setattr(
        "scripts.run_human_handoff_tool_evaluation.time.sleep",
        lambda _: None,
    )

    llm = RecordingLLM(first, client_factory=lambda config: second)
    result = llm.complete(
        [{"role": "user", "content": "Request human review"}],
        tools=[],
        tool_choice="auto",
    )

    assert result.model == "google/gemini-2.5-flash-lite"
    assert [attempt["status"] for attempt in llm.attempts] == [
        "failed",
        "succeeded",
    ]
    assert llm.attempts[0]["retryable"] is True
    assert llm.attempts[0]["provider_attempts"] == 3
    assert len(llm.calls) == 1


def test_recording_llm_does_not_retry_non_transient_failure():
    client = FakeClient(
        LLMClientError(
            "invalid request",
            model="google/gemini-2.5-flash-lite",
            provider_error_type="BadRequestError",
            status_code=400,
            attempts=1,
            retryable=False,
        )
    )
    factory_calls = []
    llm = RecordingLLM(
        client,
        client_factory=lambda config: factory_calls.append(config),
    )

    with pytest.raises(LLMClientError):
        llm.complete([{"role": "user", "content": "Request human review"}])

    assert factory_calls == []
    assert len(llm.attempts) == 1
    assert llm.attempts[0]["retryable"] is False


def test_provider_failure_report_is_inconclusive_not_a_tool_selection_failure():
    llm = RecordingLLM(FakeClient(successful_response()))
    registry = RecordingRegistry()

    report = build_report(
        llm,
        registry,
        failure={
            "stage": "underwriting_analysis",
            "category": "provider_transient",
            "error_type": "LLMClientError",
        },
    )

    assert report["status"] == "inconclusive"
    assert report["passed"] is False
    assert all(value is None for value in report["assertions"].values())
    assert report["failure"]["category"] == "provider_transient"


def test_completed_model_response_without_handoff_is_a_failed_evaluation():
    llm = RecordingLLM(FakeClient(successful_response()))
    llm.calls.append(
        {
            "model": "google/gemini-2.5-flash-lite",
            "tool_choice": "auto",
            "offered_tools": ["request_human_review"],
            "selected_tools": [],
            "finish_reason": "stop",
        }
    )
    registry = RecordingRegistry()
    analysis = SimpleNamespace(
        risk_level="unable_to_assess",
        human_review_requested=False,
        human_review_reason_code=None,
        human_review_reason=None,
    )

    report = build_report(llm, registry, analysis=analysis)

    assert report["status"] == "failed"
    assert report["passed"] is False
    assert report["assertions"]["analyst_selected_handoff_tool"] is False
    assert report["assertions"]["handoff_metadata_attached_to_analysis"] is False
