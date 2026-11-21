import json
from decimal import Decimal
import re

import pytest

from app.agents.risk_reviewer import (
    RiskReviewerAgent,
    RiskReviewerError,
    SYSTEM_PROMPT,
)
from app.core.llm import LLMClientError, LLMResult
from app.domain.committee_models import RiskReview
from app.domain.models import ExtractedFinancialSnapshot
from app.domain.underwriting_models import (
    EvidenceItem,
    RiskAnalysis,
)
from app.prompts.risk_reviewer import SYSTEM_PROMPT


def valid_snapshot():
    return ExtractedFinancialSnapshot(
        annual_revenue_inr=Decimal("9000000"),
        ebitda_inr=Decimal("2000000"),
        existing_debt_inr=Decimal("500000"),
        existing_annual_debt_service_inr=Decimal("100000"),
        current_assets_inr=Decimal("2000000"),
        current_liabilities_inr=Decimal("1000000"),
        months_operating=36,
        collateral_value_inr=Decimal("1000000"),
    )


def valid_evidence():
    return EvidenceItem(
        tool_name="get_credit_bureau_report",
        tool_call_id="bureau-call-001",
        source="bureau_score",
        finding='bureau_score = "720"',
    )


def valid_analysis(**overrides):
    payload = {
        "risk_level": "medium",
        "summary": "Debt service capacity requires further review.",
        "key_risks": ["Existing debt obligations require further assessment."],
        "mitigants": ["The business has an established operating history."],
        "missing_information": [],
        "evidence": [valid_evidence()],
        "limitations": [],
        "policy_checks": [
            {
                "rule_id": "MIN_BUREAU_SCORE",
                "status": "pass",
                "observed_value": "720",
                "threshold": "450",
                "source": "credit_bureau",
                "explanation": "Bureau score meets the minimum threshold.",
            }
        ],
        "evidence_sufficiency": {
            "status": "sufficient",
            "bureau_report_available": True,
            "bank_statement_coverage_status": "complete",
            "requested_month_count": 12,
            "available_month_count": 12,
            "coverage_pct": "100",
        },
    }

    return RiskAnalysis.model_validate({**payload, **overrides})


def valid_review(**overrides):
    payload = {
        "status": "concern",
        "assessment": (
            "Existing debt obligations require further review "
            "before the risk assessment can be considered complete."
        ),
        "challenged_findings": [],
        "additional_risks": [
            "Repayment capacity should be assessed against the proposed loan."
        ],
        "unsupported_claims": [],
        "evidence": [valid_evidence().model_dump(mode="json")],
    }

    return {**payload, **overrides}


def llm_result(content):
    return LLMResult(
        content=content,
        model="test-model",
        prompt_tokens=100,
        completion_tokens=100,
        latency_ms=1.0,
        finish_reason="stop",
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

        response = self.responses.pop(0)

        if isinstance(response, Exception):
            raise response

        return response


def make_agent(response):
    llm = FakeLLM([response])
    return RiskReviewerAgent(llm), llm


def test_risk_reviewer_returns_valid_structured_review():
    agent, _ = make_agent(llm_result(json.dumps(valid_review())))

    result = agent.review(
        financial_snapshot=valid_snapshot(),
        risk_analysis=valid_analysis(),
    )

    assert isinstance(result, RiskReview)
    assert result.status == "concern"
    assert len(result.additional_risks) == 1


def test_risk_reviewer_uses_structured_output_schema():
    agent, llm = make_agent(llm_result(json.dumps(valid_review())))

    agent.review(
        financial_snapshot=valid_snapshot(),
        risk_analysis=valid_analysis(),
    )

    response_format = llm.calls[0]["kwargs"]["response_format"]

    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["name"] == "risk_review"
    assert response_format["json_schema"]["strict"] is True


def test_risk_reviewer_does_not_receive_tools():
    agent, llm = make_agent(llm_result(json.dumps(valid_review())))

    agent.review(
        financial_snapshot=valid_snapshot(),
        risk_analysis=valid_analysis(),
    )

    kwargs = llm.calls[0]["kwargs"]

    assert "tools" not in kwargs
    assert "tool_choice" not in kwargs


def test_risk_reviewer_receives_financial_snapshot_and_analysis():
    agent, llm = make_agent(llm_result(json.dumps(valid_review())))

    snapshot = valid_snapshot()
    analysis = valid_analysis()

    agent.review(
        financial_snapshot=snapshot,
        risk_analysis=analysis,
    )

    prompt = llm.calls[0]["messages"][1]["content"]

    assert "financial_snapshot" in prompt
    assert "analyst_assessment" in prompt
    assert "9000000" in prompt
    assert "2000000" in prompt
    assert "MIN_BUREAU_SCORE" in prompt
    assert "bureau-call-001" in prompt


def test_risk_reviewer_does_not_receive_identity_or_proxy_attributes():
    agent, llm = make_agent(llm_result(json.dumps(valid_review())))

    agent.review(
        financial_snapshot=valid_snapshot(),
        risk_analysis=valid_analysis(),
    )

    prompt = llm.calls[0]["messages"][1]["content"]

    for forbidden in (
        "applicant_id",
        "business_name",
        "proprietor_name",
        "location",
        "city",
        "language",
        "ASH-A-00000",
    ):
        assert (
            re.search(
                rf"(?<![a-zA-Z0-9_]){re.escape(forbidden)}(?![a-zA-Z0-9_])",
                prompt,
                re.IGNORECASE,
            )
            is None
        ), f"Forbidden attribute {forbidden!r} found in reviewer prompt"


def test_risk_reviewer_prompt_preserves_policy_authority():
    assert "never modify" in SYSTEM_PROMPT
    assert "not_assessable" in SYSTEM_PROMPT
    assert "not a lending decision" in SYSTEM_PROMPT.lower()


def test_risk_reviewer_rejects_invalid_response():
    agent, _ = make_agent(llm_result('{"status": "approved"}'))

    with pytest.raises(
        RiskReviewerError,
        match="invalid RiskReview",
    ):
        agent.review(
            financial_snapshot=valid_snapshot(),
            risk_analysis=valid_analysis(),
        )


def test_risk_reviewer_rejects_empty_response():
    agent, _ = make_agent(llm_result(" "))

    with pytest.raises(
        RiskReviewerError,
        match="empty response",
    ):
        agent.review(
            financial_snapshot=valid_snapshot(),
            risk_analysis=valid_analysis(),
        )


def test_risk_reviewer_rejects_fabricated_evidence_reference():
    fabricated = valid_evidence().model_copy(
        update={
            "tool_call_id": "fabricated-call",
            "source": "fabricated_field",
        }
    )

    response = valid_review(evidence=[fabricated.model_dump(mode="json")])

    agent, _ = make_agent(llm_result(json.dumps(response)))

    with pytest.raises(
        RiskReviewerError,
        match="does not match the validated analyst evidence manifest",
    ):
        agent.review(
            financial_snapshot=valid_snapshot(),
            risk_analysis=valid_analysis(),
        )


def test_risk_reviewer_rejects_wrong_tool_name_for_existing_call():
    evidence = valid_evidence().model_copy(
        update={
            "tool_name": "calculate_dscr",
        }
    )

    response = valid_review(evidence=[evidence.model_dump(mode="json")])

    agent, _ = make_agent(llm_result(json.dumps(response)))

    with pytest.raises(RiskReviewerError, match="validated analyst evidence"):
        agent.review(
            financial_snapshot=valid_snapshot(),
            risk_analysis=valid_analysis(),
        )


def test_risk_reviewer_accepts_reuse_of_validated_evidence():
    evidence = valid_evidence()

    response = valid_review(evidence=[evidence.model_dump(mode="json")])

    agent, _ = make_agent(llm_result(json.dumps(response)))

    result = agent.review(
        financial_snapshot=valid_snapshot(),
        risk_analysis=valid_analysis(evidence=[evidence]),
    )

    assert result.evidence[0].tool_call_id == evidence.tool_call_id


def test_risk_reviewer_rejects_unvalidated_input_types():
    agent, _ = make_agent(llm_result(json.dumps(valid_review())))

    with pytest.raises(TypeError, match="financial_snapshot"):
        agent.review(
            financial_snapshot={},
            risk_analysis=valid_analysis(),
        )

    with pytest.raises(TypeError, match="risk_analysis"):
        agent.review(
            financial_snapshot=valid_snapshot(),
            risk_analysis={},
        )


def test_risk_reviewer_propagates_llm_client_error():
    agent, _ = make_agent(LLMClientError("Provider unavailable"))

    with pytest.raises(LLMClientError):
        agent.review(
            financial_snapshot=valid_snapshot(),
            risk_analysis=valid_analysis(),
        )


def test_risk_reviewer_does_not_mutate_analyst_assessment():
    analysis = valid_analysis()
    original = analysis.model_dump(mode="json")

    agent, _ = make_agent(llm_result(json.dumps(valid_review())))

    agent.review(
        financial_snapshot=valid_snapshot(),
        risk_analysis=analysis,
    )

    assert analysis.model_dump(mode="json") == original


def test_risk_reviewer_cannot_change_canonical_evidence_finding():
    evidence = valid_evidence()

    altered = evidence.model_copy(update={"finding": 'bureau_score = "900"'})

    response = valid_review(evidence=[altered.model_dump(mode="json")])

    agent, _ = make_agent(llm_result(json.dumps(response)))

    result = agent.review(
        financial_snapshot=valid_snapshot(),
        risk_analysis=valid_analysis(evidence=[evidence]),
    )

    assert result.evidence == [evidence]
    assert result.evidence[0].finding == evidence.finding


def test_risk_reviewer_wraps_unexpected_llm_errors():
    agent, _ = make_agent(RuntimeError("Unexpected provider failure"))

    with pytest.raises(
        RiskReviewerError,
        match="Risk reviewer LLM call failed",
    ):
        agent.review(
            financial_snapshot=valid_snapshot(),
            risk_analysis=valid_analysis(),
        )


def test_risk_reviewer_does_not_forward_identity_leaked_in_analyst_narrative():
    analysis = valid_analysis(
        summary="Applicant ASH-A-00000 from Chennai has strong financials.",
        key_risks=["Business owner identity: Riyas Example"],
        mitigants=["The business operates in Chennai."],
    )

    agent, llm = make_agent(llm_result(json.dumps(valid_review())))

    agent.review(
        financial_snapshot=valid_snapshot(),
        risk_analysis=analysis,
    )

    prompt = llm.calls[0]["messages"][1]["content"]

    for forbidden in ("ASH-A-00000", "Chennai", "Riyas Example"):
        assert forbidden not in prompt


def test_risk_reviewer_context_excludes_free_text_narrative():
    analysis = valid_analysis(
        summary="Applicant ASH-A-00000 from Chennai has strong financials.",
        key_risks=["Business owner identity: Riyas Example"],
        mitigants=["The business operates in Chennai."],
        limitations=["Applicant location requires verification."],
    )

    context = RiskReviewerAgent._build_reviewer_context(
        financial_snapshot=valid_snapshot(),
        risk_analysis=analysis,
    )

    serialized = json.dumps(context)

    for forbidden in ("ASH-A-00000", "Chennai", "Riyas Example"):
        assert forbidden not in serialized

    assert context["analyst_assessment"]["risk_level"] == "medium"
    assert context["analyst_assessment"]["policy_checks"]
    assert context["analyst_assessment"]["evidence"]
    assert context["financial_snapshot"]["annual_revenue_inr"] == "9000000"


def test_risk_reviewer_rejects_unvalidated_source_path():
    evidence = valid_evidence().model_copy(update={"source": "internal_score"})

    response = valid_review(evidence=[evidence.model_dump(mode="json")])

    agent, _ = make_agent(llm_result(json.dumps(response)))

    with pytest.raises(
        RiskReviewerError,
        match="validated analyst evidence manifest",
    ):
        agent.review(
            financial_snapshot=valid_snapshot(),
            risk_analysis=valid_analysis(),
        )


def test_risk_reviewer_prompt_requires_omission_validation():
    prompt = SYSTEM_PROMPT.lower()

    assert "before reporting a finding as omitted" in prompt
    assert "do not claim that a risk was omitted" in prompt
    assert "do not invent an omission" in prompt
    assert "independent review means independently validating" in prompt
