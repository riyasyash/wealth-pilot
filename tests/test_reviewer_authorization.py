import pytest
from decimal import Decimal
from types import SimpleNamespace

from app.domain.underwriting_models import (
    ApprovalAuthority,
    HumanReviewDecision,
    ReviewerPrincipal,
)
from app.services.reviewer_authorization import (
    ReviewerAuthorizationError,
    ReviewerAuthorizationService,
)


@pytest.fixture
def authorization_service():
    return ReviewerAuthorizationService(
        authorities={
            "Credit Officer": ApprovalAuthority(
                authority="Credit Officer",
                max_loan_inr=Decimal("1000000"),
                named_signatory_required=False,
            ),
            "Credit Committee": ApprovalAuthority(
                authority="Credit Committee",
                max_loan_inr=Decimal("5000000"),
                named_signatory_required=False,
            ),
            "Board Credit Committee": ApprovalAuthority(
                authority="Board Credit Committee",
                max_loan_inr=None,
                named_signatory_required=True,
            ),
        }
    )


@pytest.fixture
def passing_routing():
    return SimpleNamespace(route="human_review")


def authorize(
    service,
    reviewer,
    amount,
    *,
    decision="approve",
    policy_checks=None,
    routing=None,
    signatory_threshold=Decimal("5000000"),
):
    return service.authorize(
        reviewer=reviewer,
        decision=HumanReviewDecision(
            decision=decision,
            reason="Reviewed the application and supporting evidence.",
        ),
        requested_amount_inr=amount,
        named_signatory_threshold_inr=signatory_threshold,
        policy_checks=policy_checks or [],
        routing_decision=routing or SimpleNamespace(route="human_review"),
    )


def test_credit_officer_can_approve_at_authority_limit(
    authorization_service,
    passing_routing,
):
    reviewer = ReviewerPrincipal(
        reviewer_id="reviewer-001",
        authority="Credit Officer",
    )

    result = authorize(
        authorization_service,
        reviewer,
        Decimal("1000000"),
        routing=passing_routing,
    )

    assert result["reviewer_id"] == "reviewer-001"
    assert result["authority"] == "Credit Officer"


def test_credit_officer_cannot_exceed_authority_limit(
    authorization_service,
):
    reviewer = ReviewerPrincipal(
        reviewer_id="reviewer-001",
        authority="Credit Officer",
    )

    with pytest.raises(
        ReviewerAuthorizationError,
        match="exceeds",
    ):
        authorize(
            authorization_service,
            reviewer,
            Decimal("1000001"),
        )


def test_credit_committee_can_approve_at_authority_limit(
    authorization_service,
):
    reviewer = ReviewerPrincipal(
        reviewer_id="reviewer-002",
        authority="Credit Committee",
    )

    authorize(
        authorization_service,
        reviewer,
        Decimal("5000000"),
    )


def test_credit_committee_cannot_exceed_authority_limit(
    authorization_service,
):
    reviewer = ReviewerPrincipal(
        reviewer_id="reviewer-002",
        authority="Credit Committee",
    )

    with pytest.raises(ReviewerAuthorizationError, match="exceeds"):
        authorize(
            authorization_service,
            reviewer,
            Decimal("5000001"),
        )


def test_board_requires_named_signatory(
    authorization_service,
):
    reviewer = ReviewerPrincipal(
        reviewer_id="reviewer-003",
        authority="Board Credit Committee",
        is_named_signatory=False,
    )

    with pytest.raises(ReviewerAuthorizationError, match="named signatory"):
        authorize(
            authorization_service,
            reviewer,
            Decimal("10000000"),
        )


def test_named_board_signatory_can_approve_without_amount_cap(
    authorization_service,
):
    reviewer = ReviewerPrincipal(
        reviewer_id="reviewer-004",
        authority="Board Credit Committee",
        is_named_signatory=True,
    )

    authorize(
        authorization_service,
        reviewer,
        Decimal("100000000"),
    )


def test_amount_above_signatory_threshold_requires_signatory(
    authorization_service,
):
    reviewer = ReviewerPrincipal(
        reviewer_id="reviewer-002",
        authority="Board Credit Committee",
        is_named_signatory=False,
    )

    with pytest.raises(
        ReviewerAuthorizationError,
        match="named signatory",
    ):
        authorize(
            authorization_service,
            reviewer,
            Decimal("5000001"),
            signatory_threshold=Decimal("5000000"),
        )


def test_policy_failure_cannot_be_overridden(
    authorization_service,
):
    reviewer = ReviewerPrincipal(
        reviewer_id="reviewer-004",
        authority="Board Credit Committee",
        is_named_signatory=True,
    )

    failed_check = SimpleNamespace(status="fail")

    with pytest.raises(
        ReviewerAuthorizationError,
        match="policy check failed",
    ):
        authorize(
            authorization_service,
            reviewer,
            Decimal("500000"),
            policy_checks=[failed_check],
        )


def test_declined_route_cannot_be_overridden(
    authorization_service,
):
    reviewer = ReviewerPrincipal(
        reviewer_id="reviewer-004",
        authority="Board Credit Committee",
        is_named_signatory=True,
    )

    with pytest.raises(
        ReviewerAuthorizationError,
        match="explicit human confirmation",
    ):
        authorize(
            authorization_service,
            reviewer,
            Decimal("500000"),
            routing=SimpleNamespace(route="decline"),
        )


def test_non_approval_decisions_do_not_require_approval_limit(
    authorization_service,
):
    reviewer = ReviewerPrincipal(
        reviewer_id="reviewer-001",
        authority="Credit Officer",
    )

    for decision in ("reject", "request_information"):
        authorize(
            authorization_service,
            reviewer,
            Decimal("10000000"),
            decision=decision,
        )


def test_unknown_authority_is_rejected(
    authorization_service,
):
    # The principal model itself restricts known authority names.
    # This also verifies that the service fails closed if its mapping
    # is incomplete.
    service = ReviewerAuthorizationService(authorities={})

    reviewer = ReviewerPrincipal(
        reviewer_id="reviewer-001",
        authority="Credit Officer",
    )

    with pytest.raises(ReviewerAuthorizationError, match="Unknown"):
        authorize(
            service,
            reviewer,
            Decimal("500000"),
        )


def test_decline_requires_explicit_human_confirmation(authorization_service):
    reviewer = ReviewerPrincipal(
        reviewer_id="reviewer-004",
        authority="Board Credit Committee",
        is_named_signatory=True,
    )

    with pytest.raises(ReviewerAuthorizationError, match="explicit human confirmation"):
        authorize(
            authorization_service,
            reviewer,
            Decimal("500000"),
            decision="approve",
            routing=SimpleNamespace(route="decline"),
        )


def test_decline_can_be_confirmed_by_authorized_reviewer(authorization_service):
    reviewer = ReviewerPrincipal(
        reviewer_id="reviewer-004",
        authority="Board Credit Committee",
        is_named_signatory=True,
    )

    result = authorize(
        authorization_service,
        reviewer,
        Decimal("500000"),
        decision="confirm_decline",
        routing=SimpleNamespace(route="decline"),
    )

    assert result["reviewer_id"] == reviewer.reviewer_id
    assert result["authority"] == "Board Credit Committee"


def test_decline_confirmation_is_invalid_for_normal_review(authorization_service):
    reviewer = ReviewerPrincipal(
        reviewer_id="reviewer-004",
        authority="Board Credit Committee",
        is_named_signatory=True,
    )

    with pytest.raises(ReviewerAuthorizationError, match="only valid"):
        authorize(
            authorization_service,
            reviewer,
            Decimal("500000"),
            decision="confirm_decline",
            routing=SimpleNamespace(route="human_review"),
        )
