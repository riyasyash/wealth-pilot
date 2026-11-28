from __future__ import annotations

import operator
from decimal import Decimal
from typing import Annotated, Literal

from typing_extensions import TypedDict

from app.domain.models import (
    ExtractedFinancialSnapshot,
    IntakeChannel,
    IntakeResult,
    LoanApplication,
)
from app.domain.policy_models import RuleEvaluation
from app.domain.rag_models import FinancialDocumentAnswer
from app.domain.underwriting_models import EvidenceItem, RiskAnalysis, UnderwritingRequest
from app.graphs.routing import RoutingDecision
from app.domain.committee_models import (
    CommitteeRoutingDecision,
    RiskReview,
    ComplianceReview,
    CommitteeCritique,
    CommitteeAssessment,
)


class UnderwritingGraphState(TypedDict, total=False):
    # Input
    application_text: str
    application_id: str
    applicant_id: str
    channel: IntakeChannel
    owner_id: str
    thread_id: str
    user_id: str

    # Explicit underwriting metadata.
    # Do not infer these from narrative text.
    statement_start_month: str
    statement_end_month: str
    export_receivables_usd: Decimal

    # M1 — intake
    intake_result: IntakeResult
    loan_application: LoanApplication
    financial_snapshot: ExtractedFinancialSnapshot
    missing_financial_fields: list[str]

    # M4 — grounded document retrieval
    document_rag_query: str
    document_answer: FinancialDocumentAnswer
    document_rag_abstained: bool
    document_citations: list[dict]

    # M2 + M3 — risk assessment
    risk_analysis: RiskAnalysis
    risk_level: Literal[
        "low",
        "medium",
        "high",
        "unable_to_assess",
    ]
    requires_human_review: bool
    compliance_guardrail_triggered: bool

    # Deterministic policy evaluation
    policy_checks: list[RuleEvaluation]
    evidence_complete: bool
    committee_review_ready: bool
    requires_human_signoff: bool

    # Routing
    requested_amount_inr: Decimal
    auto_approval_limit_inr: Decimal
    named_signatory_threshold_inr: Decimal
    routing_decision: RoutingDecision
    route: Literal["decline", "human_review", "auto_approve"]
    terminal_status: Literal[
        "declined",
        "pending_human_review",
        "approved_by_human",
        "rejected_by_human",
        "additional_information_required",
        "auto_approval_candidate",
    ]

    # Audit events
    audit_events: Annotated[list[dict], operator.add]
    human_review_decision: dict

    risk_review: RiskReview
    compliance_review: ComplianceReview
    committee_critique: CommitteeCritique
    committee_assessment: CommitteeAssessment
    committee_revision_count: int
    committee_fair_lending_policy: str
    committee_prompt: str
    committee_routing_decision: CommitteeRoutingDecision
    committee_max_revisions: int
    underwriting_request: UnderwritingRequest
    committee_evidence_manifest: list[EvidenceItem]
    profile_conflicts: list[str]
