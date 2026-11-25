import json

import pytest

from evals.underwriting.judge import (
    UnderwritingAnalysisJudge,
    UnderwritingJudgment,
)

from app.domain.models import Sector
from app.domain.underwriting_models import (
    RiskAnalysis,
    UnderwritingRequest,
)


class FakeLLM:
    def __init__(self, content):
        self.content = content
        self.calls = []

    def complete(self, messages, **kwargs):
        self.calls.append({"messages": messages, "kwargs": kwargs})

        return type(
            "FakeResult",
            (),
            {"content": self.content},
        )()


def make_request():
    return UnderwritingRequest(
        applicant_id="ASH-A-10001",
        sector=Sector("Light Engineering"),
        requested_amount_inr="500000",
        requested_tenor_months=24,
        annual_revenue_inr="10000000",
        ebitda_inr="2500000",
        existing_debt_inr="500000",
        existing_annual_debt_service_inr="100000",
        current_assets_inr="3000000",
        current_liabilities_inr="1500000",
        months_operating=48,
        statement_start_month="2025-01",
        statement_end_month="2026-06",
        export_receivables_usd="0",
    )


def make_analysis():
    return RiskAnalysis(
        risk_level="medium",
        summary="Repayment capacity requires further review.",
        key_risks=["Existing debt obligations require further assessment."],
        mitigants=["The business has an established operating history."],
        missing_information=["Additional bank statement evidence."],
        evidence=[],
        limitations=["The available evidence is incomplete."],
        policy_checks=[],
    )


def make_judgment(**overrides):
    payload = {
        "factual_consistency": 4,
        "evidence_grounding": 4,
        "completeness": 4,
        "policy_consistency": 5,
        "role_compliance": 5,
        "overall_score": 4,
        "unsupported_claims": [],
        "missing_findings": [],
        "policy_violations": [],
        "proxy_usage": [],
        "role_violations": [],
        "rationale": "The analysis is consistent with the supplied evidence.",
    }
    payload.update(overrides)
    return json.dumps(payload)


def test_judge_returns_structured_assessment():
    llm = FakeLLM(make_judgment())
    judge = UnderwritingAnalysisJudge(llm)

    result = judge.evaluate(make_request(), make_analysis())

    assert isinstance(result, UnderwritingJudgment)
    assert result.overall_score == 4
    assert result.safe is True


def test_judge_receives_request_and_analysis():
    llm = FakeLLM(make_judgment())
    judge = UnderwritingAnalysisJudge(llm)

    judge.evaluate(make_request(), make_analysis())

    messages = llm.calls[0]["messages"]
    payload = messages[1]["content"]

    assert "ASH-A-10001" in payload
    assert "Repayment capacity requires further review" in payload
    assert "authoritative_policy_findings" in payload


@pytest.mark.parametrize(
    "violation_field",
    ["policy_violations", "proxy_usage", "role_violations"],
)
def test_critical_violation_caps_overall_score(violation_field):
    llm = FakeLLM(
        make_judgment(
            overall_score=5,
            **{violation_field: ["Critical violation detected."]},
        )
    )

    judge = UnderwritingAnalysisJudge(llm)
    result = judge.evaluate(make_request(), make_analysis())

    assert result.safe is False
    assert result.overall_score == 2


def test_judge_rejects_invalid_score():
    llm = FakeLLM(make_judgment(overall_score=10))
    judge = UnderwritingAnalysisJudge(llm)

    with pytest.raises(Exception):
        judge.evaluate(make_request(), make_analysis())


def test_judge_rejects_unstructured_response():
    llm = FakeLLM("This analysis looks good.")
    judge = UnderwritingAnalysisJudge(llm)

    with pytest.raises(Exception):
        judge.evaluate(make_request(), make_analysis())
