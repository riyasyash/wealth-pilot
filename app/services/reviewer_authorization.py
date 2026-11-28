from decimal import Decimal

from app.domain.underwriting_models import (
    ApprovalAuthority,
    HumanReviewDecision,
    ReviewerPrincipal,
)


class ReviewerAuthorizationError(Exception):
    """A reviewer is not authorized to perform the requested action."""


class ReviewerAuthorizationService:
    def __init__(self, authorities: dict[str, ApprovalAuthority]):
        self.authorities = authorities

    def authorize(
        self,
        *,
        reviewer: ReviewerPrincipal,
        decision: HumanReviewDecision,
        requested_amount_inr: Decimal,
        named_signatory_threshold_inr: Decimal,
        policy_checks: list,
        routing_decision,
    ) -> dict:
        authority = self.authorities.get(reviewer.authority)

        if authority is None:
            raise ReviewerAuthorizationError("Unknown reviewer authority.")

        if routing_decision.route == "decline":
            if decision.decision != "confirm_decline":
                raise ReviewerAuthorizationError(
                    "An automatic decline requires explicit human confirmation. "
                    "Approval or ordinary rejection is not permitted."
                )

            return self._audit_identity(reviewer, authority)

        if decision.decision == "confirm_decline":
            raise ReviewerAuthorizationError(
                "Decline confirmation is only valid for a proposed automatic decline."
            )

        if decision.decision != "approve":
            return self._audit_identity(reviewer, authority)

        # Human reviewers cannot override deterministic hard-decline conditions.
        if any(
            getattr(check, "decision_effect", "none") == "hard_decline"
            for check in policy_checks
        ):
            raise ReviewerAuthorizationError(
                "Approval is prohibited by mandatory automatic-decline policy."
            )

        if any(check.status == "fail" for check in policy_checks):
            raise ReviewerAuthorizationError(
                "Approval is prohibited because a policy check failed."
            )

        if (
            authority.max_loan_inr is not None
            and requested_amount_inr > authority.max_loan_inr
        ):
            raise ReviewerAuthorizationError(
                "Requested amount exceeds this reviewer's approval authority."
            )

        requires_signatory = (
            authority.named_signatory_required
            or requested_amount_inr > named_signatory_threshold_inr
        )

        if requires_signatory and not reviewer.is_named_signatory:
            raise ReviewerAuthorizationError(
                "A verified named signatory is required for this approval."
            )

        return self._audit_identity(reviewer, authority)

    @staticmethod
    def _audit_identity(reviewer, authority) -> dict:
        return {
            "reviewer_id": reviewer.reviewer_id,
            "authority": authority.authority,
            "is_named_signatory": reviewer.is_named_signatory,
        }
