from __future__ import annotations

from datetime import datetime, timezone

from app.domain.committee_models import (
    CommitteeAssessment,
)
from app.graphs.committee_routing import (
    DEFAULT_MAX_COMMITTEE_REVISIONS,
    decide_committee_route,
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def risk_reviewer_node(state, *, risk_reviewer) -> dict:
    review = risk_reviewer.review(
        financial_snapshot=state["financial_snapshot"],
        risk_analysis=state["risk_analysis"],
    )

    return {
        "risk_review": review,
        "audit_events": [
            {
                "event_type": "committee_risk_review_completed",
                "application_id": state["application_id"],
                "status": review.status,
                "occurred_at": _now(),
            }
        ],
    }


def compliance_reviewer_node(
    state,
    *,
    compliance_reviewer,
) -> dict:
    policy_context = (
        state["document_answer"]
        if not state.get("document_rag_abstained", True)
        else None
    )

    review = compliance_reviewer.review(
        risk_analysis=state["risk_analysis"],
        retrieved_policy_context=policy_context,
    )

    return {
        "compliance_review": review,
        "audit_events": [
            {
                "event_type": "committee_compliance_review_completed",
                "application_id": state["application_id"],
                "status": review.status,
                "occurred_at": _now(),
            }
        ],
    }


def committee_critic_node(
    state,
    *,
    committee_critic,
    max_revisions: int = DEFAULT_MAX_COMMITTEE_REVISIONS,
) -> dict:
    critique = committee_critic.review(
        analyst_assessment=state["risk_analysis"],
        risk_review=state["risk_review"],
        compliance_review=state["compliance_review"],
        validated_evidence=state["committee_evidence_manifest"],
    )

    revision_count = state.get("committee_revision_count", 0)

    routing = decide_committee_route(
        critique=critique,
        revision_count=revision_count,
        max_revisions=max_revisions,
    )

    evidence_sufficiency = state["risk_analysis"].evidence_sufficiency

    if evidence_sufficiency is None:
        # Do not construct a committee assessment without the
        # application-generated evidence sufficiency result.
        raise ValueError("Committee assessment requires validated evidence sufficiency")

    assessment = CommitteeAssessment(
        analyst_assessment=state["risk_analysis"],
        risk_review=state["risk_review"],
        compliance_review=state["compliance_review"],
        critique=critique,
        evidence_sufficiency=evidence_sufficiency,
        revision_count=revision_count,
        limitations=state["risk_analysis"].limitations,
    )

    return {
        "committee_critique": critique,
        "committee_routing_decision": routing,
        "committee_assessment": assessment,
        "committee_max_revisions": max_revisions,
        "audit_events": [
            {
                "event_type": "committee_critic_completed",
                "application_id": state["application_id"],
                "verdict": critique.verdict,
                "route": routing.route,
                "reason_code": routing.reason_code,
                "revision_count": revision_count,
                "occurred_at": _now(),
            }
        ],
    }


def analyst_revision_node(
    state,
    *,
    underwriting_session,
) -> dict:
    request = state["underwriting_request"]

    revised_analysis = underwriting_session.analyze(
        request,
        owner_id=state["owner_id"],
        thread_id=state["thread_id"],
        retrieved_policy_context=(
            state["document_answer"]
            if not state.get("document_rag_abstained", True)
            else None
        ),
        revision_feedback=state["committee_critique"],
    )

    # The Analyst performs fresh tool executions. Its evidence
    # manifest must therefore be replaced, not merged with the old one.
    evidence_complete = (
        state["financial_snapshot"].is_complete
        and not revised_analysis.missing_information
    )

    next_revision_count = state.get("committee_revision_count", 0) + 1

    return {
        "risk_analysis": revised_analysis,
        "committee_evidence_manifest": list(revised_analysis.evidence),
        "risk_level": revised_analysis.risk_level,
        "requires_human_review": (
            revised_analysis.risk_level in {"medium", "high", "unable_to_assess"}
        ),
        "policy_checks": revised_analysis.policy_checks,
        "evidence_complete": evidence_complete,
        "committee_revision_count": next_revision_count,
        "audit_events": [
            {
                "event_type": "committee_analyst_revision_completed",
                "application_id": state["application_id"],
                "revision_count": next_revision_count,
                "risk_level": revised_analysis.risk_level,
                "evidence_count": len(revised_analysis.evidence),
                "occurred_at": _now(),
            }
        ],
    }


def committee_escalation_node(state) -> dict:
    # The existing deterministic route node will convert this
    # into a human-review routing decision.
    return {
        "requires_human_review": True,
        "audit_events": [
            {
                "event_type": "committee_escalated_to_human",
                "application_id": state["application_id"],
                "reason_code": (state["committee_routing_decision"].reason_code),
                "occurred_at": _now(),
            }
        ],
    }


def select_committee_route(state):
    return state["committee_routing_decision"].route


def select_committee_entry(state):
    # Committee review requires a complete financial snapshot and
    # application-generated evidence sufficiency. Partial evidence
    # must go directly to the deterministic routing stage.
    analysis = state.get("risk_analysis")

    if (
        state.get("underwriting_request") is None
        or not state.get("evidence_complete", False)
        or analysis is None
        or analysis.evidence_sufficiency is None
    ):
        return "route"

    return "committee"
