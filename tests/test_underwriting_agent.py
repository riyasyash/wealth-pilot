import json
from decimal import Decimal

import pytest

from app.agents.underwriting import (
    UnderwritingAgent,
    UnderwritingAgentError,
)
from app.core.llm import LLMResult, LLMToolCall
from app.domain.models import Sector
from app.domain.underwriting_models import UnderwritingRequest
from app.tools import financial


def valid_request():
    return UnderwritingRequest(
        applicant_id="ASH-A-00000",
        sector=Sector.LIGHT_ENGINEERING,
        requested_amount_inr=Decimal("900000"),
        requested_tenor_months=36,
        annual_revenue_inr=Decimal("9748000"),
        ebitda_inr=Decimal("2633000"),
        existing_debt_inr=Decimal("1286492"),
        existing_annual_debt_service_inr=Decimal("296000"),
        current_assets_inr=Decimal("1386130"),
        current_liabilities_inr=Decimal("1487000"),
        months_operating=28,
        statement_start_month="2025-05",
        statement_end_month="2026-04",
    )


def llm_result(*, content=None, tool_calls=()):
    return LLMResult(
        content=content,
        model="test-model",
        prompt_tokens=10,
        completion_tokens=10,
        latency_ms=1.0,
        finish_reason="tool_calls" if tool_calls else "stop",
        tool_calls=tuple(tool_calls),
    )


VALID_ANALYSIS = json.dumps(
    {
        "risk_level": "medium",
        "summary": "Debt service capacity requires further review.",
        "key_risks": ["Statement coverage is incomplete."],
        "mitigants": ["The applicant has an established operating history."],
        "missing_information": ["Complete bank statement coverage."],
        "evidence": [
            {
                "tool_name": "calculate_dscr",
                "source": "DSCR calculation: dscr",
                "finding": "Calculated DSCR is 1.35.",
            }
        ],
        "limitations": ["Bank inflows are not verified revenue."],
    }
)


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def complete(self, messages, **kwargs):
        self.calls.append(
            {
                "messages": json.loads(json.dumps(messages)),
                "kwargs": kwargs,
            }
        )

        if not self.responses:
            raise AssertionError("Unexpected LLM call")

        return self.responses.pop(0)


def test_agent_returns_validated_risk_analysis_without_tool_calls():
    llm = FakeLLM([llm_result(content=VALID_ANALYSIS)])
    agent = UnderwritingAgent(llm)

    result = agent.analyze(valid_request())

    assert result.risk_level == "medium"
    assert len(llm.calls) == 1
    assert len(llm.calls[0]["kwargs"]["tools"]) == 5
    assert llm.calls[0]["kwargs"]["tool_choice"] == "auto"


def test_agent_executes_tool_and_preserves_tool_call_id(monkeypatch):
    executed = []

    def fake_calculate_dscr(args):
        executed.append(args)
        return {
            "dscr": "1.35",
            "currency": "INR",
        }

    monkeypatch.setattr(financial, "calculate_dscr", fake_calculate_dscr)

    call = LLMToolCall(
        id="call_dscr_1",
        name="calculate_dscr",
        arguments=json.dumps(
            {
                "ebitda_inr": "2633000",
                "existing_annual_debt_service_inr": "296000",
                "proposed_loan_amount_inr": "900000",
                "tenor_months": 36,
            }
        ),
    )

    llm = FakeLLM(
        [
            llm_result(tool_calls=[call]),
            llm_result(content=VALID_ANALYSIS),
        ]
    )

    agent = UnderwritingAgent(llm)
    result = agent.analyze(valid_request())

    assert result.risk_level == "medium"
    assert len(executed) == 1

    second_messages = llm.calls[1]["messages"]

    assistant_tool_message = next(
        message
        for message in second_messages
        if message["role"] == "assistant" and message.get("tool_calls")
    )
    tool_result_message = next(
        message for message in second_messages if message["role"] == "tool"
    )

    assert assistant_tool_message["tool_calls"][0]["id"] == "call_dscr_1"
    assert tool_result_message["tool_call_id"] == "call_dscr_1"
    assert json.loads(tool_result_message["content"])["ok"] is True


def test_agent_returns_structured_unknown_tool_result():
    call = LLMToolCall(
        id="call_unknown_1",
        name="arbitrary_function",
        arguments="{}",
    )

    llm = FakeLLM(
        [
            llm_result(tool_calls=[call]),
            llm_result(content=VALID_ANALYSIS),
        ]
    )

    agent = UnderwritingAgent(llm)
    agent.analyze(valid_request())

    tool_message = next(
        message for message in llm.calls[1]["messages"] if message["role"] == "tool"
    )

    result = json.loads(tool_message["content"])

    assert tool_message["tool_call_id"] == "call_unknown_1"
    assert result["error"]["code"] == "UNKNOWN_TOOL"


def test_agent_never_executes_more_than_tool_call_limit(monkeypatch):
    executed = []

    def fake_calculate_interest(args):
        executed.append(args)
        return {"ok": "executed"}

    monkeypatch.setattr(
        financial,
        "calculate_loan_interest",
        fake_calculate_interest,
    )

    calls = [
        LLMToolCall(
            id=f"call_interest_{index}",
            name="calculate_loan_interest",
            arguments=json.dumps(
                {
                    "principal_inr": "100000",
                    "annual_interest_rate_pct": "14",
                    "tenor_months": 12,
                }
            ),
        )
        for index in range(2)
    ]

    llm = FakeLLM(
        [
            llm_result(tool_calls=calls),
            llm_result(content=VALID_ANALYSIS),
        ]
    )

    agent = UnderwritingAgent(llm, max_tool_calls=1)
    agent.analyze(valid_request())

    assert len(executed) == 1

    tool_messages = [
        message for message in llm.calls[1]["messages"] if message["role"] == "tool"
    ]

    results = [json.loads(message["content"]) for message in tool_messages]

    assert len(results) == 2
    assert results[0]["ok"] is True
    assert results[1]["error"]["code"] == "TOOL_CALL_LIMIT_REACHED"


def test_agent_rejects_invalid_final_response():
    llm = FakeLLM([llm_result(content='{"risk_level": "approved"}')])
    agent = UnderwritingAgent(llm)

    with pytest.raises(UnderwritingAgentError):
        agent.analyze(valid_request())


def test_agent_rejects_missing_final_content():
    llm = FakeLLM([llm_result(content=None)])
    agent = UnderwritingAgent(llm)

    with pytest.raises(UnderwritingAgentError):
        agent.analyze(valid_request())


def test_agent_stops_after_maximum_llm_rounds():
    call = LLMToolCall(
        id="call_unknown_1",
        name="unknown_tool",
        arguments="{}",
    )

    llm = FakeLLM(
        [
            llm_result(tool_calls=[call]),
            llm_result(tool_calls=[call]),
        ]
    )

    agent = UnderwritingAgent(llm, max_rounds=2)

    with pytest.raises(
        UnderwritingAgentError,
        match="maximum LLM rounds",
    ):
        agent.analyze(valid_request())

    assert len(llm.calls) == 2


def test_agent_prompt_does_not_include_proxy_attributes():
    llm = FakeLLM([llm_result(content=VALID_ANALYSIS)])
    agent = UnderwritingAgent(llm)

    agent.analyze(valid_request())

    prompt = llm.calls[0]["messages"][1]["content"]

    assert "ASH-A-00000" in prompt
    assert "Light Engineering" in prompt

    for forbidden in (
        "business_name",
        "proprietor_name",
        "city",
        "location",
        "application_language",
    ):
        assert forbidden not in prompt


def test_agent_rejects_unreasonable_execution_limits():
    llm = FakeLLM([])

    with pytest.raises(ValueError):
        UnderwritingAgent(llm, max_rounds=6)

    with pytest.raises(ValueError):
        UnderwritingAgent(llm, max_tool_calls=9)
