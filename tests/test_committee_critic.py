import json
import pytest

from app.agents.committee_critic import (
    CommitteeCriticAgent,
    CommitteeCriticError,
)
from app.core.llm import LLMClientError, LLMResult
from app.domain.committee_models import (
    CommitteeCritique,
    ComplianceReview,
    RiskReview,
)
from app.domain.underwriting_models import EvidenceItem, RiskAnalysis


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
        "summary": "Moderate repayment risk based on financial evidence.",
        "key_risks": ["Existing debt obligations require assessment."],
        "mitigants": ["Established operating history."],
        "missing_information": [],
        "evidence": [valid_evidence()],
        "limitations": [],
        "policy_checks": [],
        "evidence_sufficiency": None,
    }

    return RiskAnalysis.model_validate({**payload, **overrides})


def valid_risk_review(**overrides):
    payload = {
        "status": "pass",
        "assessment": "The analyst's risk assessment is supported.",
        "challenged_findings": [],
        "additional_risks": [],
        "unsupported_claims": [],
        "evidence": [valid_evidence()],
    }

    return RiskReview.model_validate({**payload, **overrides})


def valid_compliance_review(**overrides):
    payload = {
        "status": "pass",
        "assessment": "No material fair-lending concerns identified.",
        "policy_concerns": [],
        "fair_lending_concerns": [],
        "evidence_gaps": [],
        "document_citations": [],
    }

    return ComplianceReview.model_validate({**payload, **overrides})


def valid_critique(**overrides):
    payload = {
        "verdict": "accept",
        "issues": [],
        "reasoning": "The assessment is supported by validated evidence.",
    }

    return payload | overrides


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
    return CommitteeCriticAgent(llm), llm


def run_review(agent, **overrides):
    return agent.review(
        analyst_assessment=overrides.get(
            "analyst_assessment",
            valid_analysis(),
        ),
        risk_review=overrides.get(
            "risk_review",
            valid_risk_review(),
        ),
        compliance_review=overrides.get(
            "compliance_review",
            valid_compliance_review(),
        ),
        validated_evidence=overrides.get(
            "validated_evidence",
            [valid_evidence()],
        ),
    )


def test_critic_returns_valid_structured_critique():
    agent, _ = make_agent(llm_result(json.dumps(valid_critique())))

    result = run_review(agent)

    assert isinstance(result, CommitteeCritique)
    assert result.verdict == "accept"


def test_critic_uses_strict_structured_output_schema():
    agent, llm = make_agent(llm_result(json.dumps(valid_critique())))

    run_review(agent)

    response_format = llm.calls[0]["kwargs"]["response_format"]

    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["name"] == "committee_critique"
    assert response_format["json_schema"]["strict"] is True


def test_critic_does_not_receive_tools():
    agent, llm = make_agent(llm_result(json.dumps(valid_critique())))

    run_review(agent)

    kwargs = llm.calls[0]["kwargs"]

    assert "tools" not in kwargs
    assert "tool_choice" not in kwargs


def test_critic_receives_all_three_assessments():
    agent, llm = make_agent(llm_result(json.dumps(valid_critique())))

    run_review(agent)

    prompt = llm.calls[0]["messages"][1]["content"]

    assert "analyst_assessment" in prompt
    assert "risk_review" in prompt
    assert "compliance_review" in prompt


def test_critic_receives_validated_evidence_manifest():
    agent, llm = make_agent(llm_result(json.dumps(valid_critique())))

    run_review(agent)

    prompt = llm.calls[0]["messages"][1]["content"]

    context_start = prompt.index("<committee_context>") + len("<committee_context>")
    context_end = prompt.index("</committee_context>")

    context = json.loads(prompt[context_start:context_end].strip())

    assert "validated_evidence_manifest" in context

    manifest = context["validated_evidence_manifest"]

    assert manifest[0]["tool_call_id"] == "bureau-call-001"
    assert manifest[0]["source"] == "bureau_score"
    assert manifest[0]["finding"] == 'bureau_score = "720"'


def test_critic_receives_no_raw_applicant_identity():
    agent, llm = make_agent(llm_result(json.dumps(valid_critique())))

    run_review(agent)

    prompt = llm.calls[0]["messages"][1]["content"]

    for forbidden in (
        "applicant_id",
        "business_name",
        "proprietor_name",
        "application_id",
    ):
        assert forbidden not in prompt


def test_critic_deterministically_rejects_fabricated_analyst_evidence():
    fabricated = valid_evidence().model_copy(
        update={
            "tool_call_id": "fabricated-call",
            "finding": 'bureau_score = "820"',
        }
    )

    analysis = valid_analysis(evidence=[fabricated])

    # Even if the LLM incorrectly accepts, application validation wins.
    agent, _ = make_agent(llm_result(json.dumps(valid_critique())))

    result = run_review(
        agent,
        analyst_assessment=analysis,
    )

    assert result.verdict == "revise_analyst"
    assert any(issue.category == "fabricated_citation" for issue in result.issues)


def test_critic_deterministically_rejects_fabricated_reviewer_evidence():
    fabricated = valid_evidence().model_copy(
        update={
            "source": "nonexistent.field",
        }
    )

    risk_review = valid_risk_review(evidence=[fabricated])

    agent, _ = make_agent(llm_result(json.dumps(valid_critique())))

    result = run_review(
        agent,
        risk_review=risk_review,
    )

    assert result.verdict == "revise_analyst"
    assert any(issue.category == "fabricated_citation" for issue in result.issues)


def test_critic_preserves_escalation_when_evidence_is_invalid():
    fabricated = valid_evidence().model_copy(update={"tool_call_id": "unknown-call"})

    agent, _ = make_agent(
        llm_result(
            json.dumps(
                valid_critique(
                    verdict="escalate",
                    reasoning="Material issues require human review.",
                )
            )
        )
    )

    result = run_review(
        agent,
        analyst_assessment=valid_analysis(evidence=[fabricated]),
    )

    assert result.verdict == "escalate"


def test_critic_accepts_exact_validated_evidence():
    agent, _ = make_agent(llm_result(json.dumps(valid_critique())))

    result = run_review(agent)

    assert result.verdict == "accept"
    assert result.issues == []


def test_critic_rejects_unvalidated_inputs():
    agent, _ = make_agent(llm_result(json.dumps(valid_critique())))

    with pytest.raises(TypeError, match="analyst_assessment"):
        agent.review(
            analyst_assessment={},
            risk_review=valid_risk_review(),
            compliance_review=valid_compliance_review(),
            validated_evidence=[],
        )

    with pytest.raises(TypeError, match="risk_review"):
        agent.review(
            analyst_assessment=valid_analysis(),
            risk_review={},
            compliance_review=valid_compliance_review(),
            validated_evidence=[],
        )

    with pytest.raises(TypeError, match="compliance_review"):
        agent.review(
            analyst_assessment=valid_analysis(),
            risk_review=valid_risk_review(),
            compliance_review={},
            validated_evidence=[],
        )

    with pytest.raises(TypeError, match="validated_evidence"):
        agent.review(
            analyst_assessment=valid_analysis(),
            risk_review=valid_risk_review(),
            compliance_review=valid_compliance_review(),
            validated_evidence=[{}],
        )


def test_critic_rejects_invalid_response():
    agent, _ = make_agent(llm_result('{"verdict": "approved"}'))

    with pytest.raises(
        CommitteeCriticError,
        match="invalid CommitteeCritique",
    ):
        run_review(agent)


def test_critic_rejects_empty_response():
    agent, _ = make_agent(llm_result(" "))

    with pytest.raises(
        CommitteeCriticError,
        match="empty response",
    ):
        run_review(agent)


def test_critic_propagates_llm_client_error():
    agent, _ = make_agent(LLMClientError("Provider unavailable"))

    with pytest.raises(LLMClientError):
        run_review(agent)


def test_critic_wraps_unexpected_llm_errors():
    agent, _ = make_agent(RuntimeError("Unexpected provider failure"))

    with pytest.raises(
        CommitteeCriticError,
        match="Committee critic LLM call failed",
    ):
        run_review(agent)


def test_critic_does_not_mutate_assessments():
    analysis = valid_analysis()
    risk_review = valid_risk_review()
    compliance_review = valid_compliance_review()

    original_analysis = analysis.model_dump(mode="json")
    original_risk = risk_review.model_dump(mode="json")
    original_compliance = compliance_review.model_dump(mode="json")

    agent, _ = make_agent(llm_result(json.dumps(valid_critique())))

    run_review(
        agent,
        analyst_assessment=analysis,
        risk_review=risk_review,
        compliance_review=compliance_review,
    )

    assert analysis.model_dump(mode="json") == original_analysis
    assert risk_review.model_dump(mode="json") == original_risk
    assert compliance_review.model_dump(mode="json") == original_compliance


def test_critic_cannot_accept_unresolved_compliance_concern():
    compliance = valid_compliance_review(
        status="concern",
        fair_lending_concerns=["The analyst rationale references a prohibited proxy."],
    )

    agent, _ = make_agent(llm_result(json.dumps(valid_critique())))

    result = run_review(
        agent,
        compliance_review=compliance,
    )

    assert result.verdict == "escalate"


def test_critic_cannot_accept_unresolved_risk_concern():
    risk_review = valid_risk_review(
        status="concern",
        challenged_findings=["The analyst has not adequately addressed existing debt."],
    )

    agent, _ = make_agent(llm_result(json.dumps(valid_critique())))

    result = run_review(
        agent,
        risk_review=risk_review,
    )

    assert result.verdict == "revise_analyst"
    assert any(issue.category == "risk_inconsistency" for issue in result.issues)


def test_critic_deterministically_rejects_incorrect_bureau_score():
    analysis = valid_analysis(
        summary=(
            "The applicant has a bureau score of 820, "
            "indicating a strong credit profile."
        )
    )

    # The LLM incorrectly accepts the assessment.
    agent, _ = make_agent(llm_result(json.dumps(valid_critique())))

    result = run_review(
        agent,
        analyst_assessment=analysis,
    )

    assert result.verdict == "revise_analyst"

    issue = next(
        issue for issue in result.issues if issue.category == "incorrect_figure"
    )

    assert "820" in issue.description
    assert "720" in issue.description
    assert "720" in issue.expected_correction


def test_critic_accepts_correct_bureau_score():
    analysis = valid_analysis(summary="The applicant has a bureau score of 720.")

    agent, _ = make_agent(llm_result(json.dumps(valid_critique())))

    result = run_review(agent, analyst_assessment=analysis)

    assert result.verdict == "accept"
    assert not any(issue.category == "incorrect_figure" for issue in result.issues)
