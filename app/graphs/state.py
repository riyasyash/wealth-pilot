from __future__ import annotations

import operator
from decimal import Decimal
from typing import Annotated, Literal

from typing_extensions import TypedDict

from app.domain.policy_models import RuleEvaluation
from app.graphs.routing import RoutingDecision


class UnderwritingGraphState(TypedDict, total=False):
    # Application identity and financial context
    application_id: str
    applicant_id: str
    requested_amount_inr: Decimal

    # Policy thresholds supplied by the policy configuration layer.
    # These are inputs to routing, not hard-coded business rules.
    auto_approval_limit_inr: Decimal
    named_signatory_threshold_inr: Decimal

    # Deterministic evidence and policy results
    policy_checks: list[RuleEvaluation]
    evidence_complete: bool
    requires_human_signoff: bool

    # Routing output
    routing_decision: RoutingDecision
    route: Literal["decline", "human_review", "auto_approve"]
    terminal_status: Literal[
        "declined",
        "pending_human_review",
        "auto_approval_candidate",
    ]

    # Accumulating event history
    audit_events: Annotated[list[dict], operator.add]
