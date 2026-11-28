from __future__ import annotations

from datetime import datetime, timezone

from app.core.guardrails import scan_fair_lending_rationale
from app.domain.committee_models import (
    CommitteeAssessment,
)
from app.graphs.committee_routing import (
    DEFAULT_MAX_COMMITTEE_REVISIONS,
    decide_committee_route,
    enforce_compliance_guardrail,
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def is_committee_review_ready(
    *,
    missing_financial_fields: list[str],
    profile_conflicts: list[str],
    analysis,
) -> bool:
    """
    Committee reviewers may examine a sufficiently supported case even
    when revenue verification is not assessable.

    This does not make the application eligible for approval. The
    deterministic router still evaluates every policy check.
    """
    if missing_financial_fields or profile_conflicts or analysis is None:
        return False

    evidence = analysis.evidence_sufficiency

    if evidence is None:
        return False

    if (
        evidence.status != "sufficient"
        or not evidence.bureau_report_available
        or evidence.bank_statement_coverage_status != "complete"
        or evidence.duplicate_months
        or evidence.missing_sources
    ):
        return False

    # Revenue verification is the one known limitation of the current
    # synthetic bank dataset. Other missing information remains blocking.
    for item in analysis.missing_information:
        normalized = item.lower()
        if not (
            "revenue" in normalized
            and ("bank statement" in normalized or "inflow" in normalized)
        ):
            return False

    blocking_unassessed_checks = [
        check
        for check in analysis.policy_checks
        if (
            check.status == "not_assessable" and check.rule_id != "REVENUE_VERIFICATION"
        )
    ]

    return not blocking_unassessed_checks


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

    deterministic_findings = scan_fair_lending_rationale(
        summary=state["risk_analysis"].summary,
        key_risks=state["risk_analysis"].key_risks,
        mitigants=state["risk_analysis"].mitigants,
        limitations=state["risk_analysis"].limitations,
    )

    if deterministic_findings:
        review = review.model_copy(
            update={
                "status": "concern",
                "fair_lending_concerns": list(
                    dict.fromkeys(
                        review.fair_lending_concerns + deterministic_findings
                    )
                ),
            }
        )

    return {
        "compliance_review": review,
        "audit_events": [
            {
                "event_type": "committee_compliance_review_completed",
                "application_id": state["application_id"],
                "status": review.status,
                "deterministic_guardrail_findings": len(deterministic_findings),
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
    routing = enforce_compliance_guardrail(
        routing=routing,
        compliance_review=state["compliance_review"],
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
                "compliance_guardrail_triggered": (
                    routing.reason_code == "compliance_guardrail_triggered"
                ),
                "compliance_review_status": state["compliance_review"].status,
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
    committee_review_ready = is_committee_review_ready(
        missing_financial_fields=state.get("missing_financial_fields", []),
        profile_conflicts=state.get("profile_conflicts", []),
        analysis=revised_analysis,
    )
    next_revision_count = state.get("committee_revision_count", 0) + 1

    return {
        "risk_analysis": revised_analysis,
        "committee_evidence_manifest": list(revised_analysis.evidence),
        "risk_level": revised_analysis.risk_level,
        "requires_human_review": (
            revised_analysis.risk_level in {"medium", "high", "unable_to_assess"}
            or revised_analysis.human_review_requested
        ),
        "policy_checks": revised_analysis.policy_checks,
        "evidence_complete": evidence_complete,
        "committee_review_ready": committee_review_ready,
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
    # The deterministic router preserves the explicit compliance reason.
    reason_code = state["committee_routing_decision"].reason_code
    guardrail_triggered = reason_code == "compliance_guardrail_triggered"
    return {
        "requires_human_review": True,
        "compliance_guardrail_triggered": guardrail_triggered,
        "audit_events": [
            {
                "event_type": "committee_escalated_to_human",
                "application_id": state["application_id"],
                "reason_code": reason_code,
                "occurred_at": _now(),
            }
        ],
    }


def select_committee_route(state):
    return state["committee_routing_decision"].route


def select_committee_entry(state):
    # The committee can review a case with complete financial inputs
    # and sufficient source coverage, even if revenue verification is
    # explicitly not assessable. The deterministic router remains
    # responsible for preventing approval in that situation.
    if not state.get("committee_review_ready", False):
        return "route"

    return "committee"
