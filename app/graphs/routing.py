from __future__ import annotations

from decimal import Decimal
from typing import Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from app.domain.policy_models import RuleEvaluation

Route = Literal["decline", "human_review", "auto_approve"]


class RoutingDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    route: Route
    reason_code: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    requires_named_signatory: bool = False


def _get_rule_status(rule: RuleEvaluation | dict) -> str:
    if isinstance(rule, RuleEvaluation):
        return rule.status

    return str(rule["status"])


def decide_underwriting_route(state: Mapping) -> RoutingDecision:
    """
    Deterministic underwriting route.

    An LLM risk assessment is a review signal, never an approval authority.
    """

    policy_checks: Sequence[RuleEvaluation | dict] = state.get("policy_checks", [])
    statuses = [_get_rule_status(check) for check in policy_checks]

    # Deterministic policy failure has highest precedence.
    if "fail" in statuses:
        return RoutingDecision(
            route="decline",
            reason_code="POLICY_FAILURE",
            reason=("One or more deterministic underwriting policy checks failed."),
        )

    if not policy_checks:
        return RoutingDecision(
            route="human_review",
            reason_code="POLICY_CHECKS_MISSING",
            reason="No deterministic policy checks were supplied.",
        )

    if "not_assessable" in statuses:
        return RoutingDecision(
            route="human_review",
            reason_code="POLICY_CHECKS_INCOMPLETE",
            reason=(
                "One or more policy checks could not be assessed "
                "from the available evidence."
            ),
        )

    if not all(status == "pass" for status in statuses):
        return RoutingDecision(
            route="human_review",
            reason_code="POLICY_STATUS_UNRECOGNIZED",
            reason="The policy evaluation contains an unsupported status.",
        )

    if not state.get("evidence_complete", False):
        return RoutingDecision(
            route="human_review",
            reason_code="EVIDENCE_INCOMPLETE",
            reason="Required financial or supporting evidence is incomplete.",
        )

    if state.get("document_rag_abstained", False):
        return RoutingDecision(
            route="human_review",
            reason_code="DOCUMENT_EVIDENCE_UNAVAILABLE",
            reason="The document retrieval service could not retrieve supporting evidence.",
        )

    # Borderline, high-risk, and unknown risk assessments cannot auto-approve.
    risk_level = state.get("risk_level")
    if risk_level != "low":
        return RoutingDecision(
            route="human_review",
            reason_code="RISK_REQUIRES_REVIEW",
            reason=(
                f"Risk assessment is {risk_level or 'unavailable'}; "
                "human review is required."
            ),
        )

    if state.get("requires_human_review", False):
        return RoutingDecision(
            route="human_review",
            reason_code="HUMAN_REVIEW_REQUIRED",
            reason="The underwriting assessment explicitly requires human review.",
        )

    if state.get("requires_human_signoff", False):
        return RoutingDecision(
            route="human_review",
            reason_code="POLICY_REQUIRES_SIGNOFF",
            reason="The applicable policy requires human sign-off.",
        )

    requested_amount = state.get("requested_amount_inr")
    auto_approval_limit = state.get("auto_approval_limit_inr")
    signatory_threshold = state.get("named_signatory_threshold_inr")

    if requested_amount is None or auto_approval_limit is None:
        return RoutingDecision(
            route="human_review",
            reason_code="APPROVAL_LIMIT_UNAVAILABLE",
            reason="The requested amount or auto-approval limit is unavailable.",
        )

    requested_amount = Decimal(requested_amount)
    auto_approval_limit = Decimal(auto_approval_limit)

    requires_named_signatory = (
        signatory_threshold is not None
        and requested_amount > Decimal(signatory_threshold)
    )

    if requested_amount > auto_approval_limit:
        return RoutingDecision(
            route="human_review",
            reason_code=(
                "NAMED_SIGNATORY_REQUIRED"
                if requires_named_signatory
                else "ABOVE_AUTO_APPROVAL_LIMIT"
            ),
            reason=(
                "The requested amount exceeds the named-signatory threshold."
                if requires_named_signatory
                else "The requested amount exceeds the auto-approval limit."
            ),
            requires_named_signatory=requires_named_signatory,
        )

    return RoutingDecision(
        route="auto_approve",
        reason_code="ELIGIBLE_WITHIN_AUTO_LIMIT",
        reason=(
            "Deterministic policy checks passed, evidence is complete, "
            "risk is low, and the requested amount is within the "
            "auto-approval limit."
        ),
    )
