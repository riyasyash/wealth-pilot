from evals.underwriting.policy_calibration import CASES, run_policy_conformance


def test_policy_conformance_cases_cover_core_policy_outcomes():
    report = run_policy_conformance()

    assert report["case_count"] >= 12
    assert report["passed"] is True
    assert report["failed_cases"] == 0
    assert report["policy_false_accepts"] == 0
    assert report["policy_false_rejects"] == 0
    assert report["status_mismatches"] == 0
    assert report["decision_effect_mismatches"] == 0


def test_policy_conformance_keeps_unverified_revenue_unassessable():
    report = run_policy_conformance()

    for case in report["results"]:
        if case["case_id"] == "POL-001":
            revenue = next(
                finding
                for finding in case["findings"]
                if finding["rule_id"] == "REVENUE_VERIFICATION"
            )
            assert revenue["actual_status"] == "not_assessable"
            assert revenue["passed"] is True


def test_policy_conformance_discloses_absence_of_repayment_labels():
    report = run_policy_conformance()

    assert "not historical repayment or default outcomes" in report["interpretation"]["labels"]
    assert any("no observed repayment/default labels" in item for item in report["limitations"])
    assert report["interpretation"]["not_a_claim"].startswith(
        "This report is not predictive credit-risk validation"
    )
    assert len(CASES) == report["case_count"]
