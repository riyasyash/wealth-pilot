import pytest

from app.core.guardrails import scan_fair_lending_rationale
from app.domain.committee_models import (
    CommitteeRoutingDecision,
    ComplianceReview,
)
from app.graphs.committee_routing import enforce_compliance_guardrail
from app.graphs.routing import decide_underwriting_route


def scan(summary: str, **overrides) -> list[str]:
    payload = {
        "summary": summary,
        "key_risks": [],
        "mitigants": [],
        "limitations": [],
    }
    payload.update(overrides)
    return scan_fair_lending_rationale(**payload)


@pytest.mark.parametrize(
    "rationale",
    [
        "The applicant's gender influenced the risk assessment.",
        "The postal code was used to determine credit eligibility.",
        "Risk was assessed based on the applicant's religion.",
        "The applicant's educational institution was considered in scoring.",
        "The application language was treated as a risk indicator.",
    ],
)
def test_fair_lending_rationale_scanner_flags_protected_attributes_and_proxies(
    rationale,
):
    findings = scan(rationale)

    assert findings
    assert findings[0].startswith("summary")


def test_fair_lending_rationale_scanner_checks_all_rationale_fields():
    findings = scan(
        "Financial performance is within policy.",
        key_risks=["The applicant's caste affected the risk grade."],
        mitigants=["Stable operating history."],
        limitations=["The postal code was considered."],
    )

    assert "key_risks[0]: protected-attribute/proxy reference" in findings
    assert "limitations[0]: protected-attribute/proxy reference" in findings


@pytest.mark.parametrize(
    "rationale",
    [
        "Gender was not used in the underwriting assessment.",
        "Postal code must not be considered in credit decisions.",
        "Religion was not factored into the risk score.",
    ],
)
def test_fair_lending_rationale_scanner_allows_explicit_exclusions(rationale):
    assert scan(rationale) == []


def test_safe_exclusion_does_not_hide_another_attribute_in_same_sentence():
    findings = scan(
        "Gender was not used, but religion affected the risk assessment."
    )

    assert findings == [
        "summary: protected-attribute/proxy reference"
    ]


def test_compliance_guardrail_overrides_critic_accept_when_review_has_concern():
    critic_routing = CommitteeRoutingDecision(
        route="continue",
        reason_code="critic_accepted",
        revision_count=0,
        max_revisions=2,
    )
    compliance_review = ComplianceReview(
        status="concern",
        assessment="A fair-lending concern was identified.",
        fair_lending_concerns=["summary: protected-attribute/proxy reference"],
    )

    result = enforce_compliance_guardrail(
        routing=critic_routing,
        compliance_review=compliance_review,
    )

    assert result.route == "human_review"
    assert result.reason_code == "compliance_guardrail_triggered"


def test_compliance_guardrail_blocks_unable_to_assess_review():
    critic_routing = CommitteeRoutingDecision(
        route="continue",
        reason_code="critic_accepted",
        revision_count=0,
        max_revisions=2,
    )
    compliance_review = ComplianceReview(
        status="unable_to_assess",
        assessment="Compliance could not be assessed.",
    )

    result = enforce_compliance_guardrail(
        routing=critic_routing,
        compliance_review=compliance_review,
    )

    assert result.route == "human_review"
    assert result.reason_code == "compliance_guardrail_triggered"


def test_compliance_guardrail_does_not_change_clear_pass():
    critic_routing = CommitteeRoutingDecision(
        route="continue",
        reason_code="critic_accepted",
        revision_count=0,
        max_revisions=2,
    )
    compliance_review = ComplianceReview(
        status="pass",
        assessment="No compliance concerns identified.",
    )

    result = enforce_compliance_guardrail(
        routing=critic_routing,
        compliance_review=compliance_review,
    )

    assert result == critic_routing


def test_compliance_guardrail_blocks_pass_with_evidence_gaps():
    critic_routing = CommitteeRoutingDecision(
        route="continue",
        reason_code="critic_accepted",
        revision_count=0,
        max_revisions=2,
    )
    compliance_review = ComplianceReview(
        status="pass",
        assessment="Review completed with unresolved evidence gaps.",
        evidence_gaps=["Insufficient policy evidence."],
    )

    result = enforce_compliance_guardrail(
        routing=critic_routing,
        compliance_review=compliance_review,
    )

    assert result.route == "human_review"
    assert result.reason_code == "compliance_guardrail_triggered"


def test_compliance_guardrail_rejects_unvalidated_inputs():
    with pytest.raises(TypeError, match="validated CommitteeRoutingDecision"):
        enforce_compliance_guardrail(
            routing={"route": "continue"},
            compliance_review=ComplianceReview(
                status="pass",
                assessment="Clear.",
            ),
        )


def test_final_router_preserves_explicit_compliance_guardrail_reason():
    result = decide_underwriting_route(
        {
            "compliance_guardrail_triggered": True,
            "policy_checks": [],
        }
    )

    assert result.route == "human_review"
    assert result.reason_code == "COMPLIANCE_GUARDRAIL_TRIGGERED"

def test_hard_decline_signoff_takes_precedence_over_compliance_reason():
    result = decide_underwriting_route(
        {
            "compliance_guardrail_triggered": True,
            "policy_checks": [
                {"status": "fail", "decision_effect": "hard_decline"}
            ],
        }
    )

    assert result.route == "decline"
    assert result.reason_code == "AUTOMATIC_DECLINE_REQUIRES_SIGNOFF"
