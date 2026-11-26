from app.domain.evidence_models import EvidenceSufficiency
from app.domain.policy_models import RuleEvaluation
from app.services.rationale import build_canonical_rationale


def test_canonical_rationale_uses_sorted_authoritative_findings():
    checks = [
        RuleEvaluation(
            rule_id="MIN_DSCR",
            status="pass",
            observed_value="1.8",
            threshold="1.35",
            source="policy_limits.csv",
            explanation="DSCR is 1.8; the required floor is 1.35.",
        ),
        RuleEvaluation(
            rule_id="REVENUE_VERIFICATION",
            status="not_assessable",
            observed_value=None,
            threshold="verified revenue required",
            source="bank_statements.csv",
            explanation="Revenue verification is not assessable.",
        ),
        RuleEvaluation(
            rule_id="MAX_LEVERAGE",
            status="fail",
            observed_value="7.2",
            threshold="6.0",
            source="policy_limits.csv",
            explanation="Post-loan leverage is 7.2x; the maximum is 6.0x.",
        ),
    ]

    sufficiency = EvidenceSufficiency(
        status="limited",
        bureau_report_available=True,
        bank_statement_coverage_status="partial",
        requested_month_count=18,
        available_month_count=9,
        coverage_pct="50",
        reasons=[
            "Bank statement coverage is incomplete: 9 of 18 requested months are available."
        ],
        limitations=[
            "Bank statement coverage is incomplete.",
        ],
    )

    rationale = build_canonical_rationale(
        risk_level="unable_to_assess",
        policy_checks=checks,
        evidence_sufficiency=sufficiency,
    )

    assert rationale["key_risks"] == sorted(
        [
            "Revenue verification is not assessable.",
            "Post-loan leverage is 7.2x; the maximum is 6.0x.",
            "Bank statement coverage is incomplete: 9 of 18 requested months are available.",
        ]
    )

    assert rationale["mitigants"] == ["DSCR is 1.8; the required floor is 1.35."]

    assert rationale["missing_information"] == sorted(
        [
            "Revenue verification is not assessable.",
            "Bank statement coverage is incomplete: 9 of 18 requested months are available.",
        ]
    )

    assert rationale["limitations"] == ["Bank statement coverage is incomplete."]

    assert rationale["summary"].startswith(
        "Risk classification: unable_to_assess. Evidence sufficiency: limited."
    )


def test_canonical_rationale_is_independent_of_policy_input_order():
    first = RuleEvaluation(
        rule_id="MIN_DSCR",
        status="pass",
        observed_value="1.8",
        threshold="1.35",
        source="policy_limits.csv",
        explanation="DSCR is 1.8; the required floor is 1.35.",
    )
    second = RuleEvaluation(
        rule_id="MAX_LEVERAGE",
        status="fail",
        observed_value="7.2",
        threshold="6.0",
        source="policy_limits.csv",
        explanation="Post-loan leverage is 7.2x; the maximum is 6.0x.",
    )

    sufficiency = EvidenceSufficiency(
        status="sufficient",
        bureau_report_available=True,
        bank_statement_coverage_status="complete",
        requested_month_count=18,
        available_month_count=18,
        coverage_pct="100",
    )

    forward = build_canonical_rationale(
        risk_level="medium",
        policy_checks=[first, second],
        evidence_sufficiency=sufficiency,
    )
    reverse = build_canonical_rationale(
        risk_level="medium",
        policy_checks=[second, first],
        evidence_sufficiency=sufficiency,
    )

    assert forward == reverse
