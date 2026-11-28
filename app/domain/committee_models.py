from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.domain.evidence_models import EvidenceSufficiency
from app.domain.underwriting_models import EvidenceItem, RiskAnalysis
from app.domain.rag_models import DocumentCitation

ReviewStatus = Literal[
    "pass",
    "concern",
    "unable_to_assess",
]


class RiskReview(BaseModel):
    """Independent review of the analyst's financial risk assessment."""

    model_config = ConfigDict(extra="forbid")

    status: ReviewStatus

    assessment: str = Field(min_length=1)

    challenged_findings: list[str] = Field(
        default_factory=list,
    )

    additional_risks: list[str] = Field(
        default_factory=list,
    )

    unsupported_claims: list[str] = Field(
        default_factory=list,
    )

    evidence: list[EvidenceItem] = Field(
        default_factory=list,
    )


class ComplianceReview(BaseModel):
    """Fair-lending and underwriting-policy compliance assessment."""

    model_config = ConfigDict(extra="forbid")

    status: ReviewStatus

    assessment: str = Field(min_length=1)

    policy_concerns: list[str] = Field(
        default_factory=list,
    )

    fair_lending_concerns: list[str] = Field(
        default_factory=list,
    )

    evidence_gaps: list[str] = Field(
        default_factory=list,
    )

    document_citations: list[DocumentCitation] = Field(
        default_factory=list,
    )


class CommitteeIssue(BaseModel):
    """A specific issue identified during committee criticism."""

    model_config = ConfigDict(extra="forbid")

    category: Literal[
        "fabricated_citation",
        "incorrect_figure",
        "unsupported_claim",
        "policy_conflict",
        "risk_inconsistency",
        "compliance_concern",
        "missing_evidence",
    ]

    description: str = Field(min_length=1)

    affected_claim: str | None = None

    expected_correction: str | None = None


class CommitteeCritique(BaseModel):
    """Validated critic verdict controlling the bounded revision loop."""

    model_config = ConfigDict(extra="forbid")

    verdict: Literal[
        "accept",
        "revise_analyst",
        "escalate",
    ]

    issues: list[CommitteeIssue] = Field(
        default_factory=list,
    )

    reasoning: str = Field(min_length=1)


class CommitteeAssessment(BaseModel):
    """Consolidated advisory assessment, not a lending decision."""

    model_config = ConfigDict(extra="forbid")

    analyst_assessment: RiskAnalysis

    risk_review: RiskReview

    compliance_review: ComplianceReview

    critique: CommitteeCritique

    evidence_sufficiency: EvidenceSufficiency

    revision_count: int = Field(ge=0)

    limitations: list[str] = Field(
        default_factory=list,
    )


CommitteeRoute = Literal[
    "continue",
    "revise_analyst",
    "human_review",
]

CommitteeRouteReason = Literal[
    "critic_accepted",
    "critic_requested_revision",
    "revision_limit_reached",
    "critic_escalated",
    "compliance_guardrail_triggered",
]


class CommitteeRoutingDecision(BaseModel):
    """Application-controlled routing decision for the underwriting committee."""

    model_config = ConfigDict(extra="forbid")

    route: CommitteeRoute

    reason_code: CommitteeRouteReason

    revision_count: int = Field(ge=0)

    max_revisions: int = Field(ge=1)
