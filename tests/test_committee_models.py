import pytest
from pydantic import ValidationError

from app.domain.committee_models import (
    CommitteeAssessment,
    CommitteeCritique,
    CommitteeIssue,
    ComplianceReview,
    RiskReview,
)
from app.domain.evidence_models import EvidenceSufficiency
from app.domain.rag_models import DocumentCitation
from app.domain.underwriting_models import (
    EvidenceItem,
    RiskAnalysis,
)


def valid_risk_review(**overrides):
    payload = {
        "status": "pass",
        "assessment": "The financial risk assessment is adequately supported.",
        "challenged_findings": [],
        "additional_risks": [],
        "unsupported_claims": [],
        "evidence": [],
    }
    return {**payload, **overrides}


def valid_compliance_review(**overrides):
    payload = {
        "status": "pass",
        "assessment": "The assessment complies with the supplied policies.",
        "policy_concerns": [],
        "fair_lending_concerns": [],
        "evidence_gaps": [],
        "document_citations": [],
    }
    return {**payload, **overrides}


def valid_critique(**overrides):
    payload = {
        "verdict": "accept",
        "issues": [],
        "reasoning": "All material claims are adequately supported.",
    }
    return {**payload, **overrides}


def valid_issue(**overrides):
    payload = {
        "category": "unsupported_claim",
        "description": "The assessment contains an unsupported claim.",
        "affected_claim": "The applicant has stable monthly revenue.",
        "expected_correction": "Remove or substantiate the claim.",
    }
    return {**payload, **overrides}


def valid_committee_assessment(**overrides):
    payload = {
        "analyst_assessment": RiskAnalysis(
            risk_level="low",
            summary="The available evidence supports a low-risk assessment.",
        ),
        "risk_review": RiskReview.model_validate(valid_risk_review()),
        "compliance_review": ComplianceReview.model_validate(valid_compliance_review()),
        "critique": CommitteeCritique.model_validate(valid_critique()),
        "evidence_sufficiency": EvidenceSufficiency(
            status="sufficient",
            bureau_report_available=True,
            bank_statement_coverage_status="complete",
            requested_month_count=12,
            available_month_count=12,
            coverage_pct="100",
        ),
        "revision_count": 0,
        "limitations": [],
    }
    return {**payload, **overrides}


# ---------------------------------------------------------------------
# Risk Reviewer
# ---------------------------------------------------------------------


@pytest.mark.parametrize("status", ["pass", "concern", "unable_to_assess"])
def test_risk_review_accepts_valid_statuses(status):
    review = RiskReview.model_validate(valid_risk_review(status=status))

    assert review.status == status


def test_risk_review_rejects_invalid_status():
    with pytest.raises(ValidationError):
        RiskReview.model_validate(valid_risk_review(status="approved"))


def test_risk_review_rejects_empty_assessment():
    with pytest.raises(ValidationError):
        RiskReview.model_validate(valid_risk_review(assessment=""))


def test_risk_review_accepts_evidence_item():
    evidence = EvidenceItem(
        tool_name="get_credit_bureau_report",
        tool_call_id="call-001",
        source="credit_score",
        finding="The credit score is 720.",
    )

    review = RiskReview.model_validate(valid_risk_review(evidence=[evidence]))

    assert len(review.evidence) == 1
    assert review.evidence[0].tool_call_id == "call-001"


def test_risk_review_rejects_unexpected_fields():
    with pytest.raises(ValidationError):
        RiskReview.model_validate(valid_risk_review(loan_decision="approve"))


# ---------------------------------------------------------------------
# Compliance Reviewer
# ---------------------------------------------------------------------


@pytest.mark.parametrize("status", ["pass", "concern", "unable_to_assess"])
def test_compliance_review_accepts_valid_statuses(status):
    review = ComplianceReview.model_validate(valid_compliance_review(status=status))

    assert review.status == status


def test_compliance_review_rejects_invalid_status():
    with pytest.raises(ValidationError):
        ComplianceReview.model_validate(valid_compliance_review(status="approved"))


def test_compliance_review_accepts_document_citation():
    citation = DocumentCitation(
        chunk_id="chunk-001",
        source_id="source-001",
        document_id="policy-001",
        document_title="Fair Lending Policy",
        chunk_index=0,
        source_path="policies/fair-lending.md",
        page_number=1,
    )

    review = ComplianceReview.model_validate(
        valid_compliance_review(document_citations=[citation])
    )

    assert len(review.document_citations) == 1
    assert review.document_citations[0].source_id == "source-001"


def test_compliance_review_rejects_unexpected_fields():
    with pytest.raises(ValidationError):
        ComplianceReview.model_validate(
            valid_compliance_review(approval_recommendation="approve")
        )


# ---------------------------------------------------------------------
# Committee Issues
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "category",
    [
        "fabricated_citation",
        "incorrect_figure",
        "unsupported_claim",
        "policy_conflict",
        "risk_inconsistency",
        "compliance_concern",
        "missing_evidence",
    ],
)
def test_committee_issue_accepts_valid_categories(category):
    issue = CommitteeIssue.model_validate(valid_issue(category=category))

    assert issue.category == category


def test_committee_issue_rejects_invalid_category():
    with pytest.raises(ValidationError):
        CommitteeIssue.model_validate(valid_issue(category="minor_issue"))


def test_committee_issue_requires_description():
    with pytest.raises(ValidationError):
        CommitteeIssue.model_validate(valid_issue(description=""))


# ---------------------------------------------------------------------
# Committee Critic
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "verdict",
    ["accept", "revise_analyst", "escalate"],
)
def test_committee_critique_accepts_valid_verdicts(verdict):
    critique = CommitteeCritique.model_validate(valid_critique(verdict=verdict))

    assert critique.verdict == verdict


def test_committee_critique_rejects_invalid_verdict():
    with pytest.raises(ValidationError):
        CommitteeCritique.model_validate(valid_critique(verdict="approve"))


def test_committee_critique_accepts_structured_issues():
    issue = CommitteeIssue.model_validate(valid_issue())

    critique = CommitteeCritique.model_validate(
        valid_critique(
            verdict="revise_analyst",
            issues=[issue],
        )
    )

    assert critique.verdict == "revise_analyst"
    assert len(critique.issues) == 1
    assert critique.issues[0].category == "unsupported_claim"


def test_committee_critique_rejects_empty_reasoning():
    with pytest.raises(ValidationError):
        CommitteeCritique.model_validate(valid_critique(reasoning=""))


def test_committee_critique_rejects_unexpected_fields():
    with pytest.raises(ValidationError):
        CommitteeCritique.model_validate(valid_critique(decision="approve"))


# ---------------------------------------------------------------------
# Consolidated Committee Assessment
# ---------------------------------------------------------------------


def test_committee_assessment_accepts_valid_payload():
    assessment = CommitteeAssessment.model_validate(valid_committee_assessment())

    assert assessment.revision_count == 0
    assert assessment.analyst_assessment.risk_level == "low"
    assert assessment.critique.verdict == "accept"


def test_committee_assessment_accepts_revision_count():
    assessment = CommitteeAssessment.model_validate(
        valid_committee_assessment(revision_count=2)
    )

    assert assessment.revision_count == 2


@pytest.mark.parametrize("revision_count", [-1, -10])
def test_committee_assessment_rejects_negative_revision_count(
    revision_count,
):
    with pytest.raises(ValidationError):
        CommitteeAssessment.model_validate(
            valid_committee_assessment(revision_count=revision_count)
        )


def test_committee_assessment_rejects_invalid_nested_models():
    with pytest.raises(ValidationError):
        CommitteeAssessment.model_validate(
            valid_committee_assessment(risk_review=valid_risk_review(status="approved"))
        )


def test_committee_assessment_rejects_unexpected_fields():
    with pytest.raises(ValidationError):
        CommitteeAssessment.model_validate(
            valid_committee_assessment(loan_approval="approved")
        )


def test_committee_assessment_preserves_evidence_sufficiency():
    assessment = CommitteeAssessment.model_validate(valid_committee_assessment())

    assert assessment.evidence_sufficiency.status == "sufficient"
    assert assessment.evidence_sufficiency.coverage_pct == 100
