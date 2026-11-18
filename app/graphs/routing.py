from __future__ import annotations

from decimal import Decimal
from typing import Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from app.domain.policy_models import RuleEvaluation

Route = Literal["decline", "human_review", "auto_approve"]


class RoutingDecision(BaseModel):
    """Deterministic routing result for a loan application."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    route: Route
    reason_code: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    requires_named_signatory: bool = False


def _get_rule_status(rule: RuleEvaluation | dict) -> str:
    """Read a validated rule status from a model or mapping."""

    if isinstance(rule, RuleEvaluation):
        return rule.status

    return str(rule["status"])


def decide_underwriting_route(
    state: Mapping,
) -> RoutingDecision:
    """
    Choose a deterministic underwriting route.

    Priority:
    1. A deterministic policy failure is declined.
    2. Incomplete or unassessable evidence requires human review.
    3. Explicit human-signoff requirements require human review.
    4. Loans above the auto-approval limit require human review.
    5. Auto-approval requires every policy check to pass.

    The LLM-generated risk label is deliberately not an input.
    """

    policy_checks: Sequence[RuleEvaluation | dict] = state.get("policy_checks", [])

    statuses = [_get_rule_status(check) for check in policy_checks]

    # A clear, deterministic policy failure takes precedence.
    if "fail" in statuses:
        return RoutingDecision(
            route="decline",
            reason_code="POLICY_FAILURE",
            reason=("One or more deterministic underwriting policy checks failed."),
        )

    # Missing policy checks must never result in an automatic approval.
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

    if state.get("requires_human_signoff", False):
        return RoutingDecision(
            route="human_review",
            reason_code="POLICY_REQUIRES_SIGNOFF",
            reason="The applicable policy requires human sign-off.",
        )

    requested_amount = state.get("requested_amount_inr")
    auto_approval_limit = state.get("auto_approval_limit_inr")
    named_signatory_threshold = state.get("named_signatory_threshold_inr")

    if requested_amount is None or auto_approval_limit is None:
        return RoutingDecision(
            route="human_review",
            reason_code="APPROVAL_LIMIT_UNAVAILABLE",
            reason="The requested amount or auto-approval limit is unavailable.",
        )

    requested_amount = Decimal(requested_amount)
    auto_approval_limit = Decimal(auto_approval_limit)

    requires_named_signatory = False
    if named_signatory_threshold is not None:
        requires_named_signatory = requested_amount > Decimal(named_signatory_threshold)

    if requested_amount > auto_approval_limit:
        reason_code = (
            "NAMED_SIGNATORY_REQUIRED"
            if requires_named_signatory
            else "ABOVE_AUTO_APPROVAL_LIMIT"
        )

        reason = (
            "The requested amount exceeds the named-signatory threshold."
            if requires_named_signatory
            else "The requested amount exceeds the auto-approval limit."
        )

        return RoutingDecision(
            route="human_review",
            reason_code=reason_code,
            reason=reason,
            requires_named_signatory=requires_named_signatory,
        )

    return RoutingDecision(
        route="auto_approve",
        reason_code="ELIGIBLE_WITHIN_AUTO_LIMIT",
        reason=(
            "All deterministic policy checks passed, evidence is complete, "
            "and the requested amount is within the auto-approval limit."
        ),
    )
