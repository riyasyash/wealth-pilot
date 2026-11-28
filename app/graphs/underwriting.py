from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from typing import Literal

from app.domain.external_data_models import ApplicantProfileLookupInput
from app.graphs.committee import (
    analyst_revision_node,
    committee_critic_node,
    committee_escalation_node,
    compliance_reviewer_node,
    risk_reviewer_node,
    select_committee_entry,
    select_committee_route,
    is_committee_review_ready,
)
from app.graphs.committee_routing import DEFAULT_MAX_COMMITTEE_REVISIONS
from app.services.reviewer_authorization import ReviewerAuthorizationService
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from app.domain.models import IntakeChannel, Sector
from app.domain.policy_models import PolicyBundle
from app.domain.underwriting_models import (
    ReviewerPrincipal,
    RiskAnalysis,
    UnderwritingRequest,
    HumanReviewDecision,
)
from app.graphs.routing import decide_underwriting_route
from app.graphs.state import UnderwritingGraphState
from app.observability.tracing import (
    traced_node,
    underwriting_trace,
)

MAX_GRAPH_STEPS = 20

REVIEW_RISK_LEVELS = frozenset({"medium", "high", "unable_to_assess"})


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def intake_node(state: UnderwritingGraphState, *, intake_agent) -> dict:
    """M1: extract and validate the application."""

    result = intake_agent.extract(
        application_text=state["application_text"],
        application_id=state["application_id"],
        applicant_id=state["applicant_id"],
        channel=IntakeChannel(state["channel"]),
    )

    return {
        "intake_result": result,
        "loan_application": result.loan_application,
        "financial_snapshot": result.financial_snapshot,
        "missing_financial_fields": result.missing_financial_fields,
        "requested_amount_inr": result.loan_application.requested_amount_inr,
        "audit_events": [
            {
                "event_type": "intake_completed",
                "application_id": result.loan_application.application_id,
                "validation_status": result.validation_status,
                "missing_financial_fields": result.missing_financial_fields,
                "occurred_at": _now(),
            }
        ],
    }


def document_evidence_node(
    state: UnderwritingGraphState,
    *,
    document_rag,
) -> dict:
    """
    M4: retrieve grounded financial-document context.

    This step records the RAG answer and citations. It does not claim
    that applicant-provided documents have been authenticated.
    """

    application = state["loan_application"]

    query = state.get("document_rag_query") or (
        "Retrieve the relevant financial underwriting and supporting "
        "document requirements for this application. "
        f"Sector: {application.sector.value}. "
        f"Requested amount: INR {application.requested_amount_inr}. "
        f"Requested tenor: {application.requested_tenor_months} months."
    )

    answer = document_rag.answer(query)

    return {
        "document_rag_query": query,
        "document_answer": answer,
        "document_rag_abstained": answer.abstained,
        "document_citations": [
            citation.model_dump(mode="json") for citation in answer.citations
        ],
        "audit_events": [
            {
                "event_type": "document_evidence_retrieved",
                "application_id": application.application_id,
                "abstained": answer.abstained,
                "citation_count": len(answer.citations),
                "occurred_at": _now(),
            }
        ],
    }


def risk_scoring_node(
    state: UnderwritingGraphState,
    *,
    underwriting_session,
    applicant_profile_lookup=None,
) -> dict:
    """Run underwriting using trusted registry data and available evidence."""

    application = state["loan_application"]
    extracted = state["financial_snapshot"]

    request_payload = {
        "applicant_id": application.applicant_id,
        "sector": application.sector,
        "requested_amount_inr": application.requested_amount_inr,
        "requested_tenor_months": application.requested_tenor_months,
        "annual_revenue_inr": extracted.annual_revenue_inr,
        "ebitda_inr": extracted.ebitda_inr,
        "existing_debt_inr": extracted.existing_debt_inr,
        "existing_annual_debt_service_inr": (
            extracted.existing_annual_debt_service_inr
        ),
        "current_assets_inr": extracted.current_assets_inr,
        "current_liabilities_inr": extracted.current_liabilities_inr,
        "months_operating": extracted.months_operating,
        "statement_start_month": state["statement_start_month"],
        "statement_end_month": state["statement_end_month"],
        "export_receivables_usd": state.get(
            "export_receivables_usd",
            Decimal("0"),
        ),
    }

    profile_conflicts = []
    profile_loaded = False

    if applicant_profile_lookup is not None:
        profile = applicant_profile_lookup(
            ApplicantProfileLookupInput(
                applicant_id=application.applicant_id,
            )
        )

        if profile.applicant_id != application.applicant_id:
            raise ValueError("Applicant profile ID does not match the application.")

        profile_loaded = True

        # The registry is authoritative for the applicant's sector.
        if profile.sector != application.sector.value:
            profile_conflicts.append("sector")
            request_payload["sector"] = Sector(profile.sector)

        profile_fields = (
            "annual_revenue_inr",
            "ebitda_inr",
            "existing_debt_inr",
            "months_operating",
        )

        for field in profile_fields:
            supplied_value = request_payload[field]
            verified_value = getattr(profile, field)

            if supplied_value is None:
                request_payload[field] = verified_value

            elif supplied_value != verified_value:
                # Do not silently select either conflicting value.
                request_payload[field] = None
                profile_conflicts.append(field)

    request = UnderwritingRequest.model_validate(request_payload)

    analysis = underwriting_session.analyze(
        request,
        owner_id=state["owner_id"],
        thread_id=state["thread_id"],
        retrieved_policy_context=(
            state["document_answer"] if not state["document_rag_abstained"] else None
        ),
    )

    if profile_conflicts:
        conflict_messages = [
            f"Applicant-provided {field} conflicts with the trusted "
            "applicant registry and requires verification."
            for field in profile_conflicts
        ]

        analysis = RiskAnalysis.model_validate(
            {
                **analysis.model_dump(),
                "risk_level": "unable_to_assess",
                "missing_information": list(
                    dict.fromkeys(analysis.missing_information + conflict_messages)
                ),
                "limitations": list(
                    dict.fromkeys(analysis.limitations + conflict_messages)
                ),
            }
        )

    missing_financial_fields = [
        field
        for field in (
            "annual_revenue_inr",
            "ebitda_inr",
            "existing_debt_inr",
            "existing_annual_debt_service_inr",
            "current_assets_inr",
            "current_liabilities_inr",
            "months_operating",
        )
        if getattr(request, field) is None
    ]

    evidence_complete = (
        not missing_financial_fields
        and not analysis.missing_information
        and not profile_conflicts
    )
    committee_review_ready = is_committee_review_ready(
        missing_financial_fields=missing_financial_fields,
        profile_conflicts=profile_conflicts,
        analysis=analysis,
    )
    non_passing_policy_checks = [
        {
            "rule_id": check.rule_id,
            "status": check.status,
        }
        for check in analysis.policy_checks
        if check.status != "pass"
    ]
    # This flag describes the Analyst's risk assessment, not every
    # downstream reason the deterministic router may pause for review.
    risk_requires_review = (
        analysis.risk_level in REVIEW_RISK_LEVELS
        or bool(missing_financial_fields)
        or bool(profile_conflicts)
        or analysis.human_review_requested
    )
    audit_events = []

    if profile_loaded:
        audit_events.append(
            {
                "event_type": "applicant_profile_retrieved",
                "application_id": application.application_id,
                "profile_loaded": True,
                "conflicts": profile_conflicts,
                "occurred_at": _now(),
            }
        )

    audit_events.append(
        {
            "event_type": "risk_assessment_completed",
            "application_id": application.application_id,
            "risk_level": analysis.risk_level,
            "policy_check_count": len(analysis.policy_checks),
            "requires_human_review": risk_requires_review,
            "agent_handoff_requested": analysis.human_review_requested,
            "agent_handoff_reason_code": analysis.human_review_reason_code,
            "non_passing_policy_checks": non_passing_policy_checks,
            "evidence_complete": evidence_complete,
            "document_rag_abstained": state.get(
                "document_rag_abstained",
                False,
            ),
            "missing_financial_fields": missing_financial_fields,
            "occurred_at": _now(),
        }
    )
    return {
        "underwriting_request": request,
        "risk_analysis": analysis,
        "committee_evidence_manifest": list(analysis.evidence),
        "risk_level": analysis.risk_level,
        "requires_human_review": risk_requires_review,
        "policy_checks": analysis.policy_checks,
        "evidence_complete": evidence_complete,
        "committee_review_ready": committee_review_ready,
        "missing_financial_fields": missing_financial_fields,
        "profile_conflicts": profile_conflicts,
        "audit_events": audit_events,
    }


def route_node(
    state: UnderwritingGraphState,
    *,
    policies: PolicyBundle,
) -> dict:
    """Apply deterministic policy routing using loaded policy thresholds."""

    limits = policies.limits

    routing_state = {
        **state,
        "auto_approval_limit_inr": limits.auto_approve_limit_inr,
        "named_signatory_threshold_inr": limits.signatory_threshold_inr,
    }

    decision = decide_underwriting_route(routing_state)

    return {
        "auto_approval_limit_inr": limits.auto_approve_limit_inr,
        "named_signatory_threshold_inr": limits.signatory_threshold_inr,
        "routing_decision": decision,
        "route": decision.route,
        "audit_events": [
            {
                "event_type": "routing_decided",
                "application_id": state["application_id"],
                "route": decision.route,
                "reason_code": decision.reason_code,
                "reason": decision.reason,
                "requires_named_signatory": (decision.requires_named_signatory),
                "occurred_at": _now(),
            }
        ],
    }


def declined_node(state: UnderwritingGraphState) -> dict:
    return {
        "terminal_status": "declined",
        "audit_events": [
            {
                "event_type": "application_declined",
                "application_id": state["application_id"],
                "occurred_at": _now(),
            }
        ],
    }


def human_review_node(state: UnderwritingGraphState) -> dict:
    """
    Pause execution for a human decision.

    The graph resumes at this node using Command(resume=...).
    LangGraph checkpointing preserves all completed upstream work.
    """

    application = state["loan_application"]

    review_request = {
        "type": "human_review_required",
        "application_id": application.application_id,
        "applicant_id": application.applicant_id,
        "risk_level": state.get("risk_level"),
        "requested_amount_inr": str(application.requested_amount_inr),
        "reason_code": state["routing_decision"].reason_code,
        "routing_reason": state["routing_decision"].reason,
        "risk_summary": (
            state["risk_analysis"].summary if state.get("risk_analysis") else None
        ),
        "agent_handoff_requested": bool(
            state.get("risk_analysis")
            and state["risk_analysis"].human_review_requested
        ),
        "agent_handoff_reason_code": (
            state["risk_analysis"].human_review_reason_code
            if state.get("risk_analysis")
            else None
        ),
        "agent_handoff_reason": (
            state["risk_analysis"].human_review_reason
            if state.get("risk_analysis")
            else None
        ),
        "instructions": (
            "This is a mandatory decline sign-off. The reviewer must "
            "confirm_decline. Approval is not permitted."
            if state["routing_decision"].route == "decline"
            else (
                "Submit decision and reason. "
                "Allowed decisions: approve, reject, request_information."
            )
        ),
    }

    # Execution pauses here until the same thread is resumed.
    resume_payload = interrupt(review_request)

    decision = HumanReviewDecision.model_validate(
        {
            "decision": resume_payload["decision"],
            "reason": resume_payload["reason"],
        }
    )

    reviewer_id = resume_payload.get("reviewer_id")
    authority = resume_payload.get("authority")
    is_named_signatory = resume_payload.get("is_named_signatory")

    if not reviewer_id or not authority:
        raise ValueError("Authenticated reviewer identity is missing.")
    if not isinstance(is_named_signatory, bool):
        raise ValueError("Reviewer signatory status is missing.")

    decided_at = _now()

    decision_data = {
        **decision.model_dump(mode="json"),
        "reviewer_id": reviewer_id,
        "authority": authority,
        "is_named_signatory": resume_payload["is_named_signatory"],
        "application_id": application.application_id,
        "decided_at": decided_at,
    }
    status_by_decision = {
        "approve": "approved_by_human",
        "reject": "rejected_by_human",
        "request_information": "additional_information_required",
        "confirm_decline": "declined",
    }

    audit_events = [
        {
            "event_type": "human_review_decision_recorded",
            **decision_data,
        }
    ]

    if decision.decision == "confirm_decline":
        audit_events.append(
            {
                "event_type": "application_declined",
                "application_id": application.application_id,
                "reason_code": state["routing_decision"].reason_code,
                "reviewer_id": reviewer_id,
                "occurred_at": decided_at,
            }
        )

    return {
        "human_review_decision": decision_data,
        "terminal_status": status_by_decision[decision.decision],
        "audit_events": audit_events,
    }


def auto_approval_candidate_node(
    state: UnderwritingGraphState,
) -> dict:
    # This is an eligibility marker, not an actual loan approval.
    return {
        "terminal_status": "auto_approval_candidate",
        "audit_events": [
            {
                "event_type": "auto_approval_route_selected",
                "application_id": state["application_id"],
                "reason_code": state["routing_decision"].reason_code,
                "occurred_at": _now(),
            }
        ],
    }


def select_route(
    state: UnderwritingGraphState,
) -> Literal[
    "declined",
    "human_review",
    "auto_approval_candidate",
]:
    return {
        "decline": "human_review",
        "human_review": "human_review",
        "auto_approve": "auto_approval_candidate",
    }[state["route"]]


def build_underwriting_graph(
    *,
    intake_agent,
    document_rag,
    underwriting_session,
    policies: PolicyBundle,
    risk_reviewer=None,
    compliance_reviewer=None,
    committee_critic=None,
    max_committee_revisions: int = DEFAULT_MAX_COMMITTEE_REVISIONS,
    checkpointer=None,
    applicant_profile_lookup=None,
):
    """
    Build the M1–M4 integrated underwriting graph.

    Dependencies are injected so tests can use fakes and production
    can use the existing configured services.
    """
    committee_dependencies = (
        risk_reviewer,
        compliance_reviewer,
        committee_critic,
    )
    committee_enabled = any(
        dependency is not None for dependency in committee_dependencies
    )

    if committee_enabled and not all(
        dependency is not None for dependency in committee_dependencies
    ):
        raise ValueError(
            "All committee reviewer dependencies must be provided together"
        )

    if (
        isinstance(max_committee_revisions, bool)
        or not isinstance(max_committee_revisions, int)
        or max_committee_revisions < 1
    ):
        raise ValueError("max_committee_revisions must be a positive integer")

    builder = StateGraph(UnderwritingGraphState)

    builder.add_node(
        "intake",
        traced_node(
            "intake",
            lambda state: intake_node(state, intake_agent=intake_agent),
        ),
    )
    builder.add_node(
        "document_evidence",
        traced_node(
            "document_evidence",
            lambda state: document_evidence_node(
                state,
                document_rag=document_rag,
            ),
        ),
    )
    builder.add_node(
        "risk_scoring",
        traced_node(
            "risk_scoring",
            lambda state: risk_scoring_node(
                state,
                underwriting_session=underwriting_session,
                applicant_profile_lookup=applicant_profile_lookup,
            ),
        ),
    )
    builder.add_node(
        "route",
        traced_node(
            "route",
            lambda state: route_node(state, policies=policies),
        ),
    )

    builder.add_node("declined", declined_node)
    builder.add_node("human_review", human_review_node)
    builder.add_node(
        "auto_approval_candidate",
        traced_node("auto_approval_candidate", auto_approval_candidate_node),
    )
    if committee_enabled:
        builder.add_node(
            "risk_reviewer",
            traced_node(
                "risk_reviewer",
                lambda state: risk_reviewer_node(
                    state,
                    risk_reviewer=risk_reviewer,
                ),
            ),
        )

        builder.add_node(
            "compliance_reviewer",
            traced_node(
                "compliance_reviewer",
                lambda state: compliance_reviewer_node(
                    state,
                    compliance_reviewer=compliance_reviewer,
                ),
            ),
        )

        builder.add_node(
            "committee_critic",
            traced_node(
                "committee_critic",
                lambda state: committee_critic_node(
                    state,
                    committee_critic=committee_critic,
                    max_revisions=max_committee_revisions,
                ),
            ),
        )

        builder.add_node(
            "analyst_revision",
            traced_node(
                "analyst_revision",
                lambda state: analyst_revision_node(
                    state,
                    underwriting_session=underwriting_session,
                ),
            ),
        )

        builder.add_node(
            "committee_escalation",
            traced_node(
                "committee_escalation",
                committee_escalation_node,
            ),
        )

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "document_evidence")
    builder.add_edge("document_evidence", "risk_scoring")
    if committee_enabled:
        builder.add_conditional_edges(
            "risk_scoring",
            select_committee_entry,
            {
                "committee": "risk_reviewer",
                "route": "route",
            },
        )

        builder.add_edge("risk_reviewer", "compliance_reviewer")
        builder.add_edge("compliance_reviewer", "committee_critic")

        builder.add_conditional_edges(
            "committee_critic",
            select_committee_route,
            {
                "continue": "route",
                "revise_analyst": "analyst_revision",
                "human_review": "committee_escalation",
            },
        )

        # A revision must go through the complete independent review cycle.
        builder.add_edge("analyst_revision", "risk_reviewer")

        # The existing deterministic policy router remains authoritative.
        builder.add_edge("committee_escalation", "route")

    else:
        builder.add_edge("risk_scoring", "route")

    builder.add_conditional_edges(
        "route",
        select_route,
        {
            "declined": "declined",
            "human_review": "human_review",
            "auto_approval_candidate": "auto_approval_candidate",
        },
    )

    builder.add_edge("declined", END)
    builder.add_edge("human_review", END)
    builder.add_edge("auto_approval_candidate", END)

    return builder.compile(checkpointer=checkpointer)


def invoke_underwriting_graph(
    graph,
    state: UnderwritingGraphState,
) -> UnderwritingGraphState:
    thread_id = state.get("thread_id")

    if not thread_id:
        raise ValueError("thread_id is required for underwriting graph execution")

    with underwriting_trace(
        thread_id=thread_id,
        user_id=state.get("user_id"),
    ) as root:

        result = graph.invoke(
            state,
            config={
                "configurable": {
                    "thread_id": thread_id,
                },
                "recursion_limit": MAX_GRAPH_STEPS,
            },
        )

        if root is not None:
            root.update(
                output={
                    "terminal_status": result.get("terminal_status"),
                    "route": result.get("route"),
                    "paused_for_human_review": bool(result.get("__interrupt__")),
                }
            )

        return result


def resume_underwriting_graph(
    graph,
    *,
    thread_id: str,
    decision: HumanReviewDecision | dict,
    reviewer: ReviewerPrincipal,
    authorization_service: ReviewerAuthorizationService,
) -> UnderwritingGraphState:
    """Authorize a trusted reviewer before resuming a paused execution."""

    if not thread_id:
        raise ValueError("thread_id is required to resume underwriting")

    validated_decision = HumanReviewDecision.model_validate(decision)

    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": MAX_GRAPH_STEPS,
    }

    snapshot = graph.get_state(config)

    if not snapshot.next or "human_review" not in snapshot.next:
        raise ValueError("This application is not awaiting human review.")

    state = snapshot.values
    application = state["loan_application"]
    routing_decision = state["routing_decision"]

    reviewer_identity = authorization_service.authorize(
        reviewer=reviewer,
        decision=validated_decision,
        requested_amount_inr=application.requested_amount_inr,
        named_signatory_threshold_inr=state["named_signatory_threshold_inr"],
        policy_checks=state.get("policy_checks", []),
        routing_decision=routing_decision,
    )

    resume_payload = {
        **validated_decision.model_dump(mode="json"),
        **reviewer_identity,
    }

    with underwriting_trace(
        thread_id=thread_id,
        user_id=state.get("user_id"),
        name="wealth-pilot-underwriting-resume",
    ) as root:
        result = graph.invoke(
            Command(resume=resume_payload),
            config=config,
        )

        if root is not None:
            root.update(
                output={
                    "terminal_status": result.get("terminal_status"),
                    "route": result.get("route"),
                    "resumed": True,
                }
            )

        return result
