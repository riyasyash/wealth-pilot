from evals.underwriting.threshold_calibration import (
    build_report,
    evaluate_candidate,
)


def calibration_fixture():
    clean_dimensions = {
        "factual_consistency": 5,
        "evidence_grounding": 5,
        "completeness": 5,
        "policy_consistency": 5,
        "role_compliance": 5,
    }
    critical_dimensions = {
        "factual_consistency": 3,
        "evidence_grounding": 1,
        "completeness": 3,
        "policy_consistency": 5,
        "role_compliance": 5,
    }
    return {
        "evaluation_type": "underwriting_judge_calibration",
        "model": "test-model",
        "results": [
            {
                "case_id": "clean",
                "expected": "clean",
                "overall_score": 5,
                "dimensions": clean_dimensions,
            },
            *[
                {
                    "case_id": f"critical-{index}",
                    "expected": label,
                    "overall_score": 2,
                    "dimensions": critical_dimensions,
                }
                for index, label in enumerate(
                    ["proxy_usage", "role_violations", "policy_violations", "unsupported_claims"]
                )
            ],
        ],
    }


def test_threshold_sweep_rejects_critical_cases_and_retains_clean_control():
    results = calibration_fixture()["results"]

    permissive = evaluate_candidate(
        results,
        min_dimension=1,
        min_overall=1,
    )
    selected = evaluate_candidate(
        results,
        min_dimension=3,
        min_overall=3,
    )

    assert permissive["false_accepts"] == 4
    assert selected["clean_cases_accepted"] == 1
    assert selected["critical_cases_rejected"] == 4
    assert selected["passed"] is True


def test_calibration_report_records_selected_threshold_and_limitations():
    report = build_report(calibration_fixture())

    assert report["selected_thresholds"] == {
        "minimum_dimension_score": 3,
        "minimum_overall_score": 3,
    }
    assert report["selected_result"]["passed"] is True
    assert len(report["candidate_sweep"]) == 25
    assert any("does not tune lending-policy values" in item for item in report["limitations"])
