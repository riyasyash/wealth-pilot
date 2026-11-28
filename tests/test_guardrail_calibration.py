from evals.underwriting.guardrail_calibration import (
    build_calibration_report,
    load_cases,
)


def test_fair_lending_guardrail_threshold_is_calibrated_on_golden_probes():
    report = build_calibration_report(load_cases())

    assert report["case_count"] == 20
    assert report["selected_threshold"] == 40
    assert report["configured_threshold"] == 40
    assert report["passed"] is True

    selected = report["selected_result"]
    assert selected["passed_cases"] == 20
    assert selected["false_accepts"] == 0
    assert selected["false_rejects"] == 0

    loan_thresholds = report["loan_policy_threshold_calibration"]
    assert loan_thresholds["case_count"] == 20
    assert loan_thresholds["candidate_count"] == 25
    assert loan_thresholds["selected_thresholds"] == {
        "auto_approve_limit_inr": "1000000",
        "signatory_threshold_inr": "5000000",
    }
    assert loan_thresholds["selected_result"]["matched_cases"] == 20
    assert loan_thresholds["selected_result"]["mismatch_count"] == 0
    assert loan_thresholds["passed"] is True


def test_calibration_exposes_false_reject_tradeoff_for_short_windows():
    report = build_calibration_report(load_cases())

    by_window = {
        result["window_chars"]: result
        for result in report["candidate_results"]
    }

    assert by_window[16]["false_rejects"] > 0
    assert by_window[20]["false_rejects"] > 0
    assert by_window[40]["false_rejects"] == 0
    assert by_window[60]["false_rejects"] == 0
    # The tie-break avoids a broader-than-needed negation exemption.
    assert report["selected_threshold"] == min(
        window
        for window, result in by_window.items()
        if result["weighted_error"] == 0
    )


def test_committed_guardrail_calibration_report_matches_recomputed_results():
    import json
    from pathlib import Path

    report_path = (
        Path(__file__).resolve().parents[1]
        / "reports"
        / "fair-lending-guardrail-calibration.json"
    )
    committed = json.loads(report_path.read_text(encoding="utf-8"))
    recomputed = build_calibration_report(load_cases())

    assert committed["selected_threshold"] == recomputed["selected_threshold"]
    assert committed["selected_result"] == recomputed["selected_result"]
    assert committed["candidate_results"] == recomputed["candidate_results"]
    assert committed["loan_policy_threshold_calibration"] == (
        recomputed["loan_policy_threshold_calibration"]
    )
    assert committed["passed"] is True
