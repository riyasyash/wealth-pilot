import json
from decimal import Decimal
import re

from app.services.mcp_gateway import MCPGatewayError
from app.tools.registry import ToolRegistry
import pytest

from app.agents.underwriting import (
    UnderwritingAgent,
    UnderwritingAgentError,
    _merge_limitations,
    _risk_analysis_response_format,
)
from app.core.llm import LLMResult, LLMToolCall
from app.domain.models import Sector
from app.domain.underwriting_models import (
    EvidenceItem,
    RiskAnalysis,
    UnderwritingRequest,
)
from app.domain.evidence_models import EvidenceSufficiency
from app.tools import financial
from datetime import date
from app.domain.external_data_models import CreditBureauReport
from app.tools.external_data import ExternalDataToolError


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


def valid_bureau_report(**overrides):
    payload = {
        "applicant_id": "ASH-A-00000",
        "bureau_score": 750,
        "enquiries_last_6m": 1,
        "active_trade_lines": 3,
        "dpd_30_last_12m": 0,
        "dpd_90_ever": False,
        "written_off_amount_inr": Decimal("0"),
        "report_pulled_on": date(2026, 7, 1),
    }
    payload.update(overrides)
    return CreditBureauReport.model_validate(payload)


def llm_result(*, content=None, tool_calls=(), reasoning_content=None):
    return LLMResult(
        content=content,
        model="test-model",
        prompt_tokens=10,
        completion_tokens=10,
        latency_ms=1.0,
        finish_reason="tool_calls" if tool_calls else "stop",
        tool_calls=tuple(tool_calls),
        reasoning_content=reasoning_content,
    )


def make_agent(llm, *, required_tool_names=(), **kwargs):
    return UnderwritingAgent(
        llm,
        required_tool_names=set(required_tool_names),
        **kwargs,
    )


VALID_ANALYSIS = json.dumps(
    {
        "risk_level": "medium",
        "summary": "Debt service capacity requires further review.",
        "key_risks": ["Statement coverage is incomplete."],
        "mitigants": ["The applicant has an established operating history."],
        "missing_information": ["Complete bank statement coverage."],
        "evidence": [],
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


def test_agent_rejects_final_response_before_required_tools():
    llm = FakeLLM([llm_result(content=VALID_ANALYSIS)])
    agent = UnderwritingAgent(
        llm,
        bureau_lookup=lambda args: valid_bureau_report(),
        required_tool_names={"calculate_dscr"},
    )

    with pytest.raises(
        UnderwritingAgentError,
        match="before completing all required tools",
    ):
        agent.analyze(valid_request())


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

    agent = make_agent(llm, required_tool_names=("calculate_dscr",))
    result = agent.analyze(valid_request())

    assert result.risk_level == "unable_to_assess"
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

    agent = make_agent(llm)
    agent.analyze(valid_request())

    tool_message = next(
        message for message in llm.calls[1]["messages"] if message["role"] == "tool"
    )

    result = json.loads(tool_message["content"])

    assert tool_message["tool_call_id"] == "call_unknown_1"
    assert result["error"]["code"] == "UNKNOWN_TOOL"


def test_agent_never_executes_more_than_tool_call_limit(monkeypatch):
    executed = []

    class RecordingRegistry(ToolRegistry):
        def __init__(self):
            super().__init__()
            self.rejected_attempts = []

        def record_attempt(self, name, arguments_json, result):
            self.rejected_attempts.append(
                {
                    "tool_name": name,
                    "error_code": result["error"]["code"],
                }
            )

    def fake_calculate_interest(args):
        executed.append(args)
        return {"ok": "executed"}

    monkeypatch.setattr(
        financial,
        "calculate_loan_interest",
        fake_calculate_interest,
    )

    # Instantiate after monkeypatching because ToolRegistry captures handlers
    # during initialization.
    registry = RecordingRegistry()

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

    agent = make_agent(
        llm,
        max_tool_calls=1,
        required_tool_names=("calculate_loan_interest",),
        registry=registry,
    )
    agent.analyze(valid_request())

    assert len(executed) == 1

    tool_messages = [
        message for message in llm.calls[1]["messages"] if message["role"] == "tool"
    ]

    results = [json.loads(message["content"]) for message in tool_messages]

    assert len(results) == 2
    assert results[0]["ok"] is True
    assert results[1]["error"]["code"] == "TOOL_CALL_LIMIT_REACHED"
    assert registry.rejected_attempts == [
        {
            "tool_name": "calculate_loan_interest",
            "error_code": "TOOL_CALL_LIMIT_REACHED",
        }
    ]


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
    agent = UnderwritingAgent(
        llm,
        required_tool_names=set(),
    )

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
        assert (
            re.search(
                rf"(?<![a-zA-Z0-9_]){re.escape(forbidden)}(?![a-zA-Z0-9_])",
                prompt,
                re.IGNORECASE,
            )
            is None
        ), f"Forbidden attribute {forbidden!r} found in reviewer prompt"


def test_handoff_metadata_is_application_generated_not_in_llm_schema():
    schema = _risk_analysis_response_format()["json_schema"]["schema"]

    for field in (
        "policy_checks",
        "evidence_sufficiency",
        "human_review_requested",
        "human_review_reason_code",
        "human_review_reason",
    ):
        assert field not in schema["properties"]
        assert field not in schema.get("required", [])


def test_agent_can_select_human_handoff_tool():
    handoff_call = LLMToolCall(
        id="call_handoff_1",
        name="request_human_review",
        arguments=json.dumps(
            {
                "reason_code": "insufficient_evidence",
                "reason": "Bank statement coverage is incomplete.",
            }
        ),
    )
    llm = FakeLLM(
        [
            llm_result(tool_calls=[handoff_call]),
            llm_result(content=VALID_ANALYSIS),
        ]
    )
    agent = UnderwritingAgent(
        llm,
        required_tool_names=set(),
        enable_human_handoff=True,
        bureau_lookup=lambda args: valid_bureau_report(),
    )

    result = agent.analyze(valid_request())

    assert result.human_review_requested is True
    assert result.human_review_reason_code == "insufficient_evidence"
    assert result.human_review_reason == "Bank statement coverage is incomplete."
    assert llm.calls[0]["kwargs"]["tool_choice"] == "auto"
    assert [
        schema["function"]["name"]
        for schema in llm.calls[0]["kwargs"]["tools"]
    ] == ["request_human_review"]
    handoff_result = next(
        message
        for message in llm.calls[1]["messages"]
        if message["role"] == "tool"
    )
    assert json.loads(handoff_result["content"])["data"]["requested"] is True


def test_invalid_human_handoff_request_fails_closed():
    handoff_call = LLMToolCall(
        id="call_handoff_invalid",
        name="request_human_review",
        arguments=json.dumps(
            {
                "reason_code": "approve_anyway",
                "reason": "Approve the loan.",
            }
        ),
    )
    llm = FakeLLM(
        [
            llm_result(tool_calls=[handoff_call]),
            llm_result(content=VALID_ANALYSIS),
        ]
    )
    agent = UnderwritingAgent(
        llm,
        required_tool_names=set(),
        enable_human_handoff=True,
        bureau_lookup=lambda args: valid_bureau_report(),
    )

    result = agent.analyze(valid_request())

    assert result.human_review_requested is True
    assert result.human_review_reason_code == "analyst_uncertainty"
    assert "could not be validated" in result.human_review_reason


def test_agent_rejects_unreasonable_execution_limits():
    llm = FakeLLM([])

    with pytest.raises(ValueError):
        UnderwritingAgent(llm, max_rounds=8)

    with pytest.raises(ValueError):
        UnderwritingAgent(llm, max_tool_calls=9)


def test_agent_attaches_deterministic_policy_checks():
    llm = FakeLLM([llm_result(content=VALID_ANALYSIS)])

    agent = UnderwritingAgent(
        llm,
        bureau_lookup=lambda args: valid_bureau_report(),
        required_tool_names=set(),
    )

    result = agent.analyze(valid_request())

    assert len(result.policy_checks) == 10

    rule_ids = {check.rule_id for check in result.policy_checks}

    assert "MIN_DSCR" in rule_ids
    assert "MAX_LEVERAGE" in rule_ids
    assert "MIN_BUREAU_SCORE" in rule_ids
    assert "REVENUE_VERIFICATION" in rule_ids


def test_llm_cannot_override_deterministic_policy_status():
    # The LLM attempts to claim that the bureau score passed.
    llm_analysis = json.loads(VALID_ANALYSIS)
    llm_analysis["policy_checks"] = [
        {
            "rule_id": "MIN_BUREAU_SCORE",
            "status": "pass",
            "observed_value": "900",
            "threshold": "450",
            "source": "fabricated",
            "explanation": "The score passed.",
        }
    ]

    llm = FakeLLM([llm_result(content=json.dumps(llm_analysis))])

    agent = UnderwritingAgent(
        llm,
        bureau_lookup=lambda args: valid_bureau_report(bureau_score=400),
        required_tool_names=set(),
    )

    result = agent.analyze(valid_request())

    bureau_check = next(
        check for check in result.policy_checks if check.rule_id == "MIN_BUREAU_SCORE"
    )

    assert bureau_check.status == "fail"
    assert bureau_check.observed_value == "400"
    assert bureau_check.threshold == "450"


def test_missing_bureau_report_remains_not_assessable():
    def unavailable_bureau(args):
        raise ExternalDataToolError(
            "BUREAU_REPORT_NOT_FOUND",
            "No bureau report exists.",
        )

    llm = FakeLLM([llm_result(content=VALID_ANALYSIS)])

    agent = UnderwritingAgent(
        llm,
        bureau_lookup=unavailable_bureau,
        required_tool_names=set(),
    )

    result = agent.analyze(valid_request())

    bureau_check = next(
        check for check in result.policy_checks if check.rule_id == "MIN_BUREAU_SCORE"
    )

    assert bureau_check.status == "not_assessable"
    assert bureau_check.observed_value is None


def test_policy_findings_are_included_in_llm_context():
    llm = FakeLLM([llm_result(content=VALID_ANALYSIS)])

    agent = UnderwritingAgent(
        llm,
        bureau_lookup=lambda args: valid_bureau_report(),
        required_tool_names=set(),
    )

    agent.analyze(valid_request())

    prompt = llm.calls[0]["messages"][1]["content"]

    assert "<deterministic_policy_findings>" in prompt
    assert "MIN_DSCR" in prompt
    assert "REVENUE_VERIFICATION" in prompt


def test_agent_accepts_evidence_from_successful_tool_execution(monkeypatch):
    def fake_calculate_dscr(args):
        return {
            "dscr": "1.35",
            "currency": "INR",
        }

    monkeypatch.setattr(
        financial,
        "calculate_dscr",
        fake_calculate_dscr,
    )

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

    analysis = json.loads(VALID_ANALYSIS)
    analysis["evidence"] = [
        {
            "tool_name": "calculate_dscr",
            "tool_call_id": "call_dscr_1",
            "source": "dscr",
            "finding": "DSCR is 1.35",
        }
    ]

    llm = FakeLLM(
        [
            llm_result(tool_calls=[call]),
            llm_result(content=json.dumps(analysis)),
        ]
    )

    agent = make_agent(
        llm,
        bureau_lookup=lambda args: valid_bureau_report(),
        required_tool_names=("calculate_dscr",),
    )

    result = agent.analyze(valid_request())

    assert len(result.evidence) == 1
    assert result.evidence[0].tool_call_id == "call_dscr_1"
    assert result.evidence[0].source == "dscr"
    assert result.evidence[0].finding == 'dscr = "1.35"'


def test_agent_rejects_evidence_for_unexecuted_tool_call():
    analysis = json.loads(VALID_ANALYSIS)
    analysis["evidence"] = [
        {
            "tool_name": "calculate_dscr",
            "tool_call_id": "fabricated_call",
            "source": "dscr",
            "finding": "DSCR is 1.35",
        }
    ]

    llm = FakeLLM([llm_result(content=json.dumps(analysis))])

    agent = UnderwritingAgent(
        llm, bureau_lookup=lambda args: valid_bureau_report(), required_tool_names=set()
    )

    with pytest.raises(
        UnderwritingAgentError,
        match="not successfully executed",
    ):
        agent.analyze(valid_request())


def test_agent_rejects_evidence_for_nonexistent_field(monkeypatch):
    def fake_calculate_dscr(args):
        return {"dscr": "1.35"}

    monkeypatch.setattr(
        financial,
        "calculate_dscr",
        fake_calculate_dscr,
    )

    call = LLMToolCall(
        id="call_dscr_2",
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

    analysis = json.loads(VALID_ANALYSIS)
    analysis["evidence"] = [
        {
            "tool_name": "calculate_dscr",
            "tool_call_id": "call_dscr_2",
            "source": "fabricated_field",
            "finding": "Some fabricated result",
        }
    ]

    llm = FakeLLM(
        [
            llm_result(tool_calls=[call]),
            llm_result(content=json.dumps(analysis)),
        ]
    )

    agent = make_agent(
        llm,
        bureau_lookup=lambda args: valid_bureau_report(),
        required_tool_names=("calculate_dscr",),
    )

    with pytest.raises(
        UnderwritingAgentError,
        match="does not exist",
    ):
        agent.analyze(valid_request())


def test_agent_rejects_tool_name_mismatch(monkeypatch):
    def fake_calculate_dscr(args):
        return {"dscr": "1.35"}

    monkeypatch.setattr(
        financial,
        "calculate_dscr",
        fake_calculate_dscr,
    )

    call = LLMToolCall(
        id="call_dscr_3",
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

    analysis = json.loads(VALID_ANALYSIS)
    analysis["evidence"] = [
        {
            "tool_name": "calculate_loan_interest",
            "tool_call_id": "call_dscr_3",
            "source": "dscr",
            "finding": "Some result",
        }
    ]

    llm = FakeLLM(
        [
            llm_result(tool_calls=[call]),
            llm_result(content=json.dumps(analysis)),
        ]
    )

    agent = make_agent(
        llm,
        bureau_lookup=lambda args: valid_bureau_report(),
        required_tool_names=("calculate_dscr",),
    )

    with pytest.raises(
        UnderwritingAgentError,
        match="does not match",
    ):
        agent.analyze(valid_request())


def test_agent_replaces_llm_fabricated_finding_with_actual_value(monkeypatch):
    def fake_calculate_dscr(args):
        return {"dscr": "1.35"}

    monkeypatch.setattr(
        financial,
        "calculate_dscr",
        fake_calculate_dscr,
    )

    call = LLMToolCall(
        id="call_dscr_4",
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

    analysis = json.loads(VALID_ANALYSIS)
    analysis["evidence"] = [
        {
            "tool_name": "calculate_dscr",
            "tool_call_id": "call_dscr_4",
            "source": "dscr",
            "finding": "The DSCR is 9.99 and the loan is safe.",
        }
    ]

    llm = FakeLLM(
        [
            llm_result(tool_calls=[call]),
            llm_result(content=json.dumps(analysis)),
        ]
    )

    agent = make_agent(
        llm,
        bureau_lookup=lambda args: valid_bureau_report(),
        required_tool_names=("calculate_dscr",),
    )

    result = agent.analyze(valid_request())

    assert result.evidence[0].finding == 'dscr = "1.35"'
    assert "9.99" not in result.evidence[0].finding


def test_agent_preserves_reasoning_content_across_tool_rounds(monkeypatch):
    def fake_calculate_dscr(args):
        return {
            "dscr": "1.35",
            "currency": "INR",
        }

    monkeypatch.setattr(
        financial,
        "calculate_dscr",
        fake_calculate_dscr,
    )

    call = LLMToolCall(
        id="call_dscr_reasoning",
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

    reasoning = "opaque-provider-reasoning-metadata"

    llm = FakeLLM(
        [
            llm_result(
                tool_calls=[call],
                reasoning_content=reasoning,
            ),
            llm_result(content=VALID_ANALYSIS),
        ]
    )

    agent = make_agent(llm, required_tool_names=("calculate_dscr",))
    agent.analyze(valid_request())

    second_round_messages = llm.calls[1]["messages"]

    assistant_message = next(
        message
        for message in second_round_messages
        if message["role"] == "assistant" and message.get("tool_calls")
    )

    assert assistant_message["reasoning_content"] == reasoning


def test_resolve_evidence_path_without_data_prefix():
    data = {"dscr": "1.7914"}

    assert UnderwritingAgent._resolve_evidence_path(data, "dscr") == "1.7914"


def test_resolve_evidence_path_with_data_prefix():
    data = {"dscr": "1.7914"}

    assert UnderwritingAgent._resolve_evidence_path(data, "data.dscr") == "1.7914"


def test_resolve_evidence_path_rejects_unknown_field():
    data = {"dscr": "1.7914"}

    with pytest.raises(UnderwritingAgentError):
        UnderwritingAgent._resolve_evidence_path(data, "data.nonexistent")


def test_resolve_evidence_path_supports_bracket_list_index():
    data = {
        "data_quality_notes": [
            "First note",
            "Second note",
            "Third note",
        ]
    }

    assert (
        UnderwritingAgent._resolve_evidence_path(data, "data.data_quality_notes[2]")
        == "Third note"
    )


def test_resolve_evidence_path_supports_dot_list_index():
    data = {
        "data_quality_notes": [
            "First note",
            "Second note",
            "Third note",
        ]
    }

    assert (
        UnderwritingAgent._resolve_evidence_path(data, "data.data_quality_notes.2")
        == "Third note"
    )


def test_resolve_evidence_path_accepts_empty_list():
    data = {
        "duplicate_months": [],
    }

    assert (
        UnderwritingAgent._resolve_evidence_path(
            data,
            "data.duplicate_months",
        )
        == []
    )


def test_resolve_evidence_path_rejects_non_empty_list():
    data = {
        "duplicate_months": ["2025-01"],
    }

    with pytest.raises(
        UnderwritingAgentError,
        match="non-empty list",
    ):
        UnderwritingAgent._resolve_evidence_path(
            data,
            "data.duplicate_months",
        )


def test_validate_evidence_canonicalizes_singleton_list_citation():
    evidence = [
        EvidenceItem(
            tool_name="get_bank_statement_analysis",
            tool_call_id="call_bank",
            source="duplicate_months",
            finding="Duplicate months were found.",
        )
    ]

    executed_tool_results = {
        "call_bank": {
            "tool_name": "get_bank_statement_analysis",
            "data": {
                "duplicate_months": ["2025-01"],
            },
        }
    }

    validated = UnderwritingAgent._validate_evidence(
        evidence,
        executed_tool_results,
    )

    assert len(validated) == 1
    assert validated[0].source == "duplicate_months.0"
    assert validated[0].finding == 'duplicate_months.0 = "2025-01"'


def test_validate_evidence_does_not_canonicalize_multi_item_list():
    evidence = [
        EvidenceItem(
            tool_name="get_bank_statement_analysis",
            tool_call_id="call_bank",
            source="duplicate_months",
            finding="Duplicate months were found.",
        )
    ]

    executed_tool_results = {
        "call_bank": {
            "tool_name": "get_bank_statement_analysis",
            "data": {
                "duplicate_months": ["2025-01", "2025-02"],
            },
        }
    }

    with pytest.raises(
        UnderwritingAgentError,
        match="non-empty list",
    ):
        UnderwritingAgent._validate_evidence(
            evidence,
            executed_tool_results,
        )


def test_resolve_evidence_path_accepts_indexed_non_empty_list():
    data = {
        "duplicate_months": ["2025-01"],
    }

    assert (
        UnderwritingAgent._resolve_evidence_path(
            data,
            "data.duplicate_months.0",
        )
        == "2025-01"
    )


def test_resolve_evidence_path_rejects_null():
    data = {
        "bureau_score": None,
    }

    with pytest.raises(
        UnderwritingAgentError,
        match="non-null scalar",
    ):
        UnderwritingAgent._resolve_evidence_path(
            data,
            "data.bureau_score",
        )


def test_evidence_manifest_explains_list_citation_rules():
    manifest = UnderwritingAgent._build_evidence_manifest(
        executed_tool_results={},
    )

    assert "empty list is valid evidence" in manifest
    assert "duplicate_months=[]" in manifest
    assert "duplicate_months.0" in manifest
    assert "Never cite a non-empty list as a whole" in manifest


def test_resolve_evidence_path_rejects_out_of_range_index():
    data = {"data_quality_notes": ["First note"]}

    with pytest.raises(UnderwritingAgentError):
        UnderwritingAgent._resolve_evidence_path(data, "data.data_quality_notes[2]")


def test_agent_passes_tool_failure_to_llm_and_retries(monkeypatch):
    attempts = 0

    def fail_once_then_succeed(args):
        nonlocal attempts
        attempts += 1

        if attempts == 1:
            raise financial.FinancialToolError(
                "REFERENCE_DATA_UNAVAILABLE",
                "Reference rates are temporarily unavailable.",
            )

        return {
            "dscr": "1.35",
            "currency": "INR",
        }

    monkeypatch.setattr(
        financial,
        "calculate_dscr",
        fail_once_then_succeed,
    )

    call = LLMToolCall(
        id="call_dscr_retry",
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
            llm_result(
                tool_calls=[
                    LLMToolCall(
                        id="call_dscr_retry_2",
                        name="calculate_dscr",
                        arguments=call.arguments,
                    )
                ]
            ),
            llm_result(content=VALID_ANALYSIS),
        ]
    )

    agent = make_agent(
        llm,
        required_tool_names=("calculate_dscr",),
        bureau_lookup=lambda args: valid_bureau_report(),
    )

    result = agent.analyze(valid_request())

    assert result.risk_level == "unable_to_assess"
    assert attempts == 2

    retry_messages = llm.calls[1]["messages"]
    tool_messages = [message for message in retry_messages if message["role"] == "tool"]

    failed_result = json.loads(tool_messages[-1]["content"])

    assert failed_result["ok"] is False
    assert failed_result["error"]["code"] == "REFERENCE_DATA_UNAVAILABLE"


def test_agent_does_not_accept_low_risk_with_partial_bank_coverage(monkeypatch):
    from app.domain.external_data_models import BankStatementAnalysis
    from app.tools import external_data

    monkeypatch.setattr(
        financial,
        "calculate_dscr",
        lambda args: {"dscr": "1.79", "currency": "INR"},
    )
    monkeypatch.setattr(
        financial,
        "calculate_loan_interest",
        lambda args: {"monthly_emi_inr": "10000"},
    )
    monkeypatch.setattr(
        external_data,
        "get_credit_bureau_report",
        lambda args: valid_bureau_report(),
    )
    monkeypatch.setattr(
        external_data,
        "get_bank_statement_analysis",
        lambda args: BankStatementAnalysis(
            applicant_id="ASH-A-00000",
            start_month="2025-01",
            end_month="2026-06",
            requested_month_count=18,
            available_month_count=1,
            statement_count=1,
            coverage_pct=Decimal("5.56"),
            coverage_status="partial",
            available_months=["2025-01"],
            missing_months=[
                "2025-02",
                "2025-03",
                "2025-04",
                "2025-05",
                "2025-06",
                "2025-07",
                "2025-08",
                "2025-09",
                "2025-10",
                "2025-11",
                "2025-12",
                "2026-01",
                "2026-02",
                "2026-03",
                "2026-04",
                "2026-05",
                "2026-06",
            ],
            duplicate_months=[],
            records=[],
            data_quality_notes=[],
        ),
    )

    calls = [
        LLMToolCall(
            id="dscr",
            name="calculate_dscr",
            arguments=json.dumps(
                {
                    "ebitda_inr": "2633000",
                    "existing_annual_debt_service_inr": "296000",
                    "proposed_loan_amount_inr": "900000",
                    "tenor_months": 36,
                }
            ),
        ),
        LLMToolCall(
            id="interest",
            name="calculate_loan_interest",
            arguments=json.dumps(
                {
                    "principal_inr": "900000",
                    "annual_interest_rate_pct": "14",
                    "tenor_months": 36,
                }
            ),
        ),
        LLMToolCall(
            id="bureau",
            name="get_credit_bureau_report",
            arguments=json.dumps({"applicant_id": "ASH-A-00000"}),
        ),
        LLMToolCall(
            id="bank",
            name="get_bank_statement_analysis",
            arguments=json.dumps(
                {
                    "applicant_id": "ASH-A-00000",
                    "start_month": "2025-01",
                    "end_month": "2026-06",
                }
            ),
        ),
    ]

    low_risk_analysis = json.loads(VALID_ANALYSIS)
    low_risk_analysis["risk_level"] = "low"
    low_risk_analysis["summary"] = "The applicant is low risk."

    llm = FakeLLM(
        [
            llm_result(tool_calls=calls),
            llm_result(content=json.dumps(low_risk_analysis)),
        ]
    )

    agent = UnderwritingAgent(
        llm,
        bureau_lookup=lambda args: valid_bureau_report(),
    )

    result = agent.analyze(valid_request())

    assert result.evidence_sufficiency.status == "limited"
    assert result.evidence_sufficiency.coverage_pct == Decimal("5.56")
    assert result.risk_level == "unable_to_assess"
    assert "low-risk classification cannot be supported" in result.summary


def test_merge_limitations_deduplicates_case_and_punctuation():
    result = _merge_limitations(
        model_limitations=[
            "Mock bank inflows are not correlated with declared revenue.",
            "Declared EBITDA has not been independently verified.",
        ],
        application_limitations=[
            "Mock bank inflows are not correlated with declared revenue",
        ],
    )

    assert len(result) == 2
    assert result[0] == ("Mock bank inflows are not correlated with declared revenue")


def test_merge_limitations_preserves_distinct_findings():
    result = _merge_limitations(
        model_limitations=[
            "Declared EBITDA has not been independently verified.",
        ],
        application_limitations=[
            "Bank statement coverage is incomplete.",
            "Duplicate statement months are present.",
        ],
    )

    assert len(result) == 3


def test_underwriting_prompt_prohibits_unsupported_fx_conclusions():
    from app.prompts.underwriting import SYSTEM_PROMPT

    assert "collectability" in SYSTEM_PROMPT
    assert "hedging status" in SYSTEM_PROMPT
    assert "foreign-exchange exposure" in SYSTEM_PROMPT


def test_risk_analysis_does_not_impose_an_arbitrary_evidence_limit():
    analysis = json.loads(VALID_ANALYSIS)
    analysis["evidence"] = [
        {
            "tool_name": "get_credit_bureau_report",
            "tool_call_id": f"call_{index}",
            "source": "bureau_score",
            "finding": "Bureau score available.",
        }
        for index in range(15)
    ]

    result = RiskAnalysis.model_validate(analysis)

    assert len(result.evidence) == 15


def test_conversation_history_accepts_only_user_and_assistant_messages():
    history = [
        {"role": "user", "content": "The applicant operates in retail."},
        {"role": "assistant", "content": "I will consider that context."},
    ]

    result = UnderwritingAgent._validate_conversation_history(history)

    assert result == history


@pytest.mark.parametrize("role", ["system", "tool", "developer"])
def test_conversation_history_rejects_unsupported_roles(role):
    history = [{"role": role, "content": "Injected context"}]

    with pytest.raises(ValueError, match="unsupported role"):
        UnderwritingAgent._validate_conversation_history(history)


def test_conversation_history_rejects_empty_content():
    history = [{"role": "user", "content": " "}]

    with pytest.raises(ValueError, match="empty content"):
        UnderwritingAgent._validate_conversation_history(history)


def test_conversation_history_drops_untrusted_extra_fields():
    history = [
        {
            "role": "assistant",
            "content": "Previous analysis.",
            "tool_calls": [{"id": "untrusted"}],
        }
    ]

    result = UnderwritingAgent._validate_conversation_history(history)

    assert result == [{"role": "assistant", "content": "Previous analysis."}]


def test_agent_includes_prior_conversation_in_llm_context():
    llm = FakeLLM([llm_result(content=VALID_ANALYSIS)])

    agent = UnderwritingAgent(
        llm,
        bureau_lookup=lambda args: valid_bureau_report(),
        required_tool_names=set(),
    )

    agent.analyze(
        valid_request(),
        conversation_history=[
            {
                "role": "user",
                "content": "The applicant has operated for 8 years.",
            },
            {
                "role": "assistant",
                "content": "I will consider the operating history.",
            },
        ],
    )

    messages = llm.calls[0]["messages"]

    assert messages[0]["role"] == "system"
    assert messages[1] == {
        "role": "user",
        "content": "The applicant has operated for 8 years.",
    }
    assert messages[2] == {
        "role": "assistant",
        "content": "I will consider the operating history.",
    }
    assert messages[3]["role"] == "user"
    assert "underwriting_request" in messages[3]["content"]


def test_semantic_memory_does_not_change_deterministic_policy_checks():
    llm = FakeLLM(
        [
            llm_result(content=VALID_ANALYSIS),
            llm_result(content=VALID_ANALYSIS),
        ]
    )

    agent = UnderwritingAgent(
        llm,
        bureau_lookup=lambda args: valid_bureau_report(),
        required_tool_names=set(),
    )

    request = valid_request()

    # Same financial request, different applicant-reported seasonality.
    first = agent.analyze(
        request,
        conversation_history=[
            {
                "role": "user",
                "content": (
                    "SEMANTIC MEMORY\n"
                    "business_seasonality: Peak orders occur between "
                    "October and January"
                ),
            }
        ],
    )

    second = agent.analyze(
        request,
        conversation_history=[
            {
                "role": "user",
                "content": (
                    "SEMANTIC MEMORY\n"
                    "business_seasonality: Demand is consistent throughout "
                    "the year"
                ),
            }
        ],
    )

    # The LLM receives different contextual facts.
    first_history = llm.calls[0]["messages"]
    second_history = llm.calls[1]["messages"]

    assert "October and January" in first_history[1]["content"]
    assert "consistent throughout" in second_history[1]["content"]

    # Application-generated policy results remain identical because
    # they are evaluated from the same validated financial request
    # and the same bureau evidence.
    assert [check.model_dump() for check in first.policy_checks] == [
        check.model_dump() for check in second.policy_checks
    ]


def test_underwriting_prompt_requires_explicit_seasonality_validation():
    from app.prompts.underwriting import SYSTEM_PROMPT

    assert "business_seasonality" in SYSTEM_PROMPT
    assert "applicant-reported" in SYSTEM_PROMPT
    assert "not independently verified" in SYSTEM_PROMPT
    assert "cannot be validated" in SYSTEM_PROMPT
    assert "Never infer revenue, cash flow" in SYSTEM_PROMPT


def test_mcp_bureau_failure_remains_not_assessable():
    def unavailable_bureau(args):
        raise MCPGatewayError("Credit bureau evidence could not be retrieved.")

    llm = FakeLLM([llm_result(content=VALID_ANALYSIS)])

    agent = UnderwritingAgent(
        llm,
        bureau_lookup=unavailable_bureau,
        required_tool_names=set(),
    )

    result = agent.analyze(valid_request())

    bureau_check = next(
        check for check in result.policy_checks if check.rule_id == "MIN_BUREAU_SCORE"
    )

    assert bureau_check.status == "not_assessable"
    assert bureau_check.observed_value is None


def test_agent_records_tool_rejected_when_not_pending(monkeypatch):
    class RecordingRegistry(ToolRegistry):
        def __init__(self):
            super().__init__()
            self.rejected_attempts = []

        def record_attempt(self, name, arguments_json, result):
            self.rejected_attempts.append(
                {
                    "tool_name": name,
                    "error_code": result["error"]["code"],
                }
            )

    monkeypatch.setattr(
        financial,
        "calculate_dscr",
        lambda args: {"dscr": "1.35", "currency": "INR"},
    )

    arguments = json.dumps(
        {
            "ebitda_inr": "2633000",
            "existing_annual_debt_service_inr": "296000",
            "proposed_loan_amount_inr": "900000",
            "tenor_months": 36,
        }
    )

    first_call = LLMToolCall(
        id="call_dscr_first",
        name="calculate_dscr",
        arguments=arguments,
    )

    duplicate_call = LLMToolCall(
        id="call_dscr_duplicate",
        name="calculate_dscr",
        arguments=arguments,
    )

    llm = FakeLLM(
        [
            llm_result(tool_calls=[first_call]),
            llm_result(tool_calls=[duplicate_call]),
            llm_result(content=VALID_ANALYSIS),
        ]
    )

    registry = RecordingRegistry()

    agent = make_agent(
        llm,
        required_tool_names=("calculate_dscr",),
        registry=registry,
    )

    agent.analyze(valid_request())

    assert registry.rejected_attempts == [
        {
            "tool_name": "calculate_dscr",
            "error_code": "TOOL_NOT_PENDING",
        }
    ]


@pytest.mark.parametrize(
    "path",
    [
        "content.data.bureau_score",
        "content.bureau_score",
        "data.bureau_score",
        "bureau_score",
    ],
)
def test_resolve_evidence_path_normalizes_transport_prefixes(path):
    data = {"bureau_score": 782}

    assert UnderwritingAgent._resolve_evidence_path(data, path) == 782


def test_validate_evidence_normalizes_content_data_prefix():
    evidence = [
        EvidenceItem(
            tool_name="get_credit_bureau_report",
            tool_call_id="call_bureau",
            source="content.data.bureau_score",
            finding="Bureau score is 782.",
        )
    ]

    executed_tool_results = {
        "call_bureau": {
            "tool_name": "get_credit_bureau_report",
            "data": {
                "bureau_score": 782,
            },
        }
    }

    validated = UnderwritingAgent._validate_evidence(
        evidence,
        executed_tool_results,
    )

    assert validated[0].source == "bureau_score"
    assert validated[0].finding == "bureau_score = 782"


def test_agent_executes_required_loan_interest_from_validated_dscr_inputs(monkeypatch):
    executed_interest = []

    def fake_calculate_dscr(args):
        return {
            "assessment_rate_pct": "13.5",
            "dscr": "1.42",
            "currency": "INR",
        }

    def fake_calculate_loan_interest(args):
        executed_interest.append(args)
        return {
            "principal_inr": str(args.principal_inr),
            "annual_interest_rate_pct": str(args.annual_interest_rate_pct),
            "tenor_months": args.tenor_months,
            "monthly_emi_inr": "30500.00",
            "total_repayment_inr": "1098000.00",
            "total_interest_inr": "198000.00",
            "repayment_method": "monthly_reducing_balance",
            "currency": "INR",
        }

    monkeypatch.setattr(financial, "calculate_dscr", fake_calculate_dscr)
    monkeypatch.setattr(financial, "calculate_loan_interest", fake_calculate_loan_interest)

    dscr_call = LLMToolCall(
        id="call_dscr_required",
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
            llm_result(tool_calls=[dscr_call]),
            # Simulate a provider returning a final response despite tool_choice=required.
            llm_result(content=VALID_ANALYSIS),
            llm_result(content=VALID_ANALYSIS),
        ]
    )

    agent = make_agent(
        llm,
        required_tool_names=("calculate_dscr", "calculate_loan_interest"),
        bureau_lookup=lambda args: valid_bureau_report(),
    )
    result = agent.analyze(valid_request())

    assert len(executed_interest) == 1
    assert executed_interest[0].principal_inr == valid_request().requested_amount_inr
    assert executed_interest[0].annual_interest_rate_pct == Decimal("13.5")
    assert executed_interest[0].tenor_months == valid_request().requested_tenor_months
    assert result.risk_level == "unable_to_assess"

    final_messages = llm.calls[2]["messages"]
    app_tool_call = next(
        message for message in final_messages
        if message.get("role") == "assistant"
        and message.get("tool_calls")
        and message["tool_calls"][0]["id"].startswith("app_required_")
    )
    app_tool_result = next(
        message for message in final_messages
        if message.get("role") == "tool"
        and message.get("tool_call_id", "").startswith("app_required_")
    )
    assert app_tool_call["tool_calls"][0]["function"]["name"] == "calculate_loan_interest"
    assert json.loads(app_tool_result["content"])["ok"] is True


def test_agent_does_not_invent_loan_interest_rate_when_dscr_result_is_missing(monkeypatch):
    monkeypatch.setattr(
        financial,
        "calculate_dscr",
        lambda args: {"dscr": "1.35", "currency": "INR"},
    )
    dscr_call = LLMToolCall(
        id="call_dscr_without_rate",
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
            llm_result(tool_calls=[dscr_call]),
            llm_result(content=VALID_ANALYSIS),
        ]
    )
    agent = make_agent(
        llm,
        required_tool_names=("calculate_dscr", "calculate_loan_interest"),
        bureau_lookup=lambda args: valid_bureau_report(),
    )

    with pytest.raises(
        UnderwritingAgentError,
        match="without the validated DSCR assessment rate",
    ):
        agent.analyze(valid_request())

def test_agent_requires_handoff_for_limited_evidence():
    handoff_call = LLMToolCall(
        id="call_handoff_limited",
        name="request_human_review",
        arguments=json.dumps(
            {
                "reason_code": "insufficient_evidence",
                "reason": "One requested bank statement month is missing.",
            }
        ),
    )
    llm = FakeLLM(
        [
            llm_result(tool_calls=[handoff_call]),
            llm_result(content=VALID_ANALYSIS),
        ]
    )
    agent = UnderwritingAgent(
        llm,
        required_tool_names=set(),
        enable_human_handoff=True,
        bureau_lookup=lambda args: valid_bureau_report(),
    )
    agent._evaluate_evidence_sufficiency = lambda request, results: EvidenceSufficiency(
        status="limited",
        bureau_report_available=True,
        bank_statement_coverage_status="partial",
        requested_month_count=18,
        available_month_count=17,
        coverage_pct="94.44",
        missing_sources=[],
        reasons=["One requested statement month is missing."],
    )

    result = agent.analyze(valid_request())

    assert result.human_review_requested is True
    assert len(llm.calls) == 2
    assert llm.calls[0]["kwargs"]["tool_choice"] == "auto"
    assert llm.calls[0]["kwargs"]["tools"][0]["function"]["name"] == "request_human_review"


def test_agent_fails_closed_if_model_omits_mandatory_handoff():
    # The model declines both the initial handoff request and the one bounded
    # safety-escalation retry. The agent must then fail closed.
    llm = FakeLLM(
        [
            llm_result(content=VALID_ANALYSIS),
            llm_result(content=VALID_ANALYSIS),
        ]
    )
    agent = UnderwritingAgent(
        llm,
        required_tool_names=set(),
        enable_human_handoff=True,
        bureau_lookup=lambda args: valid_bureau_report(),
    )
    agent._evaluate_evidence_sufficiency = lambda request, results: EvidenceSufficiency(
        status="insufficient",
        bureau_report_available=False,
        bank_statement_coverage_status="unavailable",
        missing_sources=["credit_bureau_report", "bank_statement_analysis"],
    )

    with pytest.raises(
        UnderwritingAgentError,
        match="Mandatory human review was not requested despite insufficient evidence",
    ):
        agent.analyze(valid_request())

    assert len(llm.calls) == 2
    assert all(call["kwargs"]["tool_choice"] == "auto" for call in llm.calls)
    assert "MANDATORY SAFETY ESCALATION" in llm.calls[1]["messages"][-1]["content"]

