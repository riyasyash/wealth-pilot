from decimal import Decimal

import pytest

from app.domain.policy_models import RuleEvaluation
from app.graphs.routing import decide_underwriting_route
from app.graphs.underwriting import (
    build_underwriting_graph,
    invoke_underwriting_graph,
)


def passing_check(rule_id: str = "DSCR") -> RuleEvaluation:
    return RuleEvaluation(
        rule_id=rule_id,
        status="pass",
        observed_value="1.8",
        threshold="1.25",
        source="underwriting_policy",
        explanation="The observed value meets the policy threshold.",
    )


def failing_check(rule_id: str = "DSCR") -> RuleEvaluation:
    return RuleEvaluation(
        rule_id=rule_id,
        status="fail",
        decision_effect="hard_decline",
        observed_value="0.8",
        threshold="1.25",
        source="underwriting_policy",
        explanation="The observed value meets an automatic-decline condition.",
    )


def base_state() -> dict:
    return {
        "application_id": "ASH-TEST-001",
        "applicant_id": "ASH-APPLICANT-001",
        "requested_amount_inr": Decimal("800000"),
        "auto_approval_limit_inr": Decimal("1000000"),
        "named_signatory_threshold_inr": Decimal("5000000"),
        "policy_checks": [passing_check()],
        "evidence_complete": True,
        "requires_human_signoff": False,
        "risk_level": "low",
        "requires_human_review": False,
    }


def test_all_checks_pass_within_limit_auto_approves():
    decision = decide_underwriting_route(base_state())

    assert decision.route == "auto_approve"
    assert decision.reason_code == "ELIGIBLE_WITHIN_AUTO_LIMIT"


def test_deterministic_policy_failure_declines():
    state = base_state()
    state["policy_checks"] = [failing_check()]
    state["evidence_complete"] = False

    decision = decide_underwriting_route(state)

    # A clear policy failure takes precedence over missing evidence.
    assert decision.route == "decline"
    assert decision.reason_code == "AUTOMATIC_DECLINE_REQUIRES_SIGNOFF"


def test_incomplete_evidence_requires_human_review():
    state = base_state()
    state["evidence_complete"] = False

    decision = decide_underwriting_route(state)

    assert decision.route == "human_review"
    assert decision.reason_code == "EVIDENCE_INCOMPLETE"


def test_unassessable_policy_check_requires_human_review():
    state = base_state()
    state["policy_checks"] = [
        RuleEvaluation(
            rule_id="BUREAU",
            status="not_assessable",
            source="credit_bureau",
            explanation="The bureau report was unavailable.",
        )
    ]

    decision = decide_underwriting_route(state)

    assert decision.route == "human_review"
    assert decision.reason_code == "POLICY_CHECKS_INCOMPLETE"


def test_missing_policy_checks_never_auto_approve():
    state = base_state()
    state["policy_checks"] = []

    decision = decide_underwriting_route(state)

    assert decision.route == "human_review"
    assert decision.reason_code == "POLICY_CHECKS_MISSING"


def test_amount_above_auto_approval_limit_requires_review():
    state = base_state()
    state["requested_amount_inr"] = Decimal("1500000")

    decision = decide_underwriting_route(state)

    assert decision.route == "human_review"
    assert decision.reason_code == "ABOVE_AUTO_APPROVAL_LIMIT"


def test_amount_above_named_signatory_threshold_requires_signatory():
    state = base_state()
    state["requested_amount_inr"] = Decimal("6000000")

    decision = decide_underwriting_route(state)

    assert decision.route == "human_review"
    assert decision.reason_code == "NAMED_SIGNATORY_REQUIRED"
    assert decision.requires_named_signatory is True


def test_explicit_policy_signoff_requires_human_review():
    state = base_state()
    state["requires_human_signoff"] = True

    decision = decide_underwriting_route(state)

    assert decision.route == "human_review"
    assert decision.reason_code == "POLICY_REQUIRES_SIGNOFF"


def test_missing_auto_approval_limit_requires_human_review():
    state = base_state()
    state.pop("auto_approval_limit_inr")

    decision = decide_underwriting_route(state)

    assert decision.route == "human_review"
    assert decision.reason_code == "APPROVAL_LIMIT_UNAVAILABLE"


@pytest.mark.parametrize(
    ("amount", "expected_route"),
    [
        ("1000000", "auto_approve"),
        ("1000000.01", "human_review"),
        ("5000000", "human_review"),
        ("5000000.01", "human_review"),
    ],
)
def test_amount_boundaries(amount, expected_route):
    state = base_state()
    state["requested_amount_inr"] = Decimal(amount)

    decision = decide_underwriting_route(state)

    assert decision.route == expected_route


@pytest.mark.parametrize(
    "risk_level",
    ["medium", "high", "unable_to_assess"],
)
def test_non_low_risk_requires_human_review(risk_level):
    state = base_state()
    state["risk_level"] = risk_level

    decision = decide_underwriting_route(state)

    assert decision.route == "human_review"
    assert decision.reason_code == "RISK_REQUIRES_REVIEW"


def test_low_risk_with_human_review_signal_requires_review():
    state = base_state()
    state["requires_human_review"] = True

    decision = decide_underwriting_route(state)

    assert decision.route == "human_review"
    assert decision.reason_code == "HUMAN_REVIEW_REQUIRED"


def test_policy_failure_precedes_risk_review():
    state = base_state()
    state["policy_checks"] = [failing_check()]
    state["risk_level"] = "medium"

    decision = decide_underwriting_route(state)

    assert decision.route == "decline"
    assert decision.reason_code == "AUTOMATIC_DECLINE_REQUIRES_SIGNOFF"


def test_non_hard_policy_failure_requires_human_review():
    state = base_state()
    state["policy_checks"] = [
        RuleEvaluation(
            rule_id="THIN_FILE",
            status="fail",
            decision_effect="manual_review",
            observed_value="active_trade_lines=0",
            threshold="active_trade_lines >= 1",
            source="bureau_reports.csv",
            explanation="No active trade lines exist.",
        )
    ]

    decision = decide_underwriting_route(state)

    assert decision.route == "human_review"
    assert decision.reason_code == "POLICY_STANDARD_REQUIRES_REVIEW"


def test_dscr_between_one_and_policy_floor_requires_review():
    state = base_state()
    state["policy_checks"] = [
        RuleEvaluation(
            rule_id="MIN_DSCR",
            status="fail",
            decision_effect="manual_review",
            observed_value="1.20",
            threshold="1.35",
            source="underwriting_policy",
            explanation="DSCR is below the sector floor but at least 1.00.",
        )
    ]

    decision = decide_underwriting_route(state)

    assert decision.route == "human_review"


def test_hard_decline_is_proposed_for_human_signoff():
    state = base_state()
    state["policy_checks"] = [failing_check("MIN_DSCR")]

    decision = decide_underwriting_route(state)

    assert decision.route == "decline"
    assert decision.reason_code == "AUTOMATIC_DECLINE_REQUIRES_SIGNOFF"
