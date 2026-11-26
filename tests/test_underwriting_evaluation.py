import json

from pathlib import Path

import pytest

from evals.underwriting.runner import (
    DEFAULT_CASES,
    execute_case,
    load_cases,
)
from evals.underwriting.scorers import (
    score_bias_pairs,
    score_case,
)
from app.policies.loader import load_policy_bundle
from evals.underwriting.scorers import _compare_pair_inputs


def test_golden_set_has_at_least_twenty_unique_cases():
    dataset = load_cases(DEFAULT_CASES)

    assert len(dataset.cases) >= 20
    assert len(dataset.case_ids) == len(dataset.cases)


def test_golden_set_contains_adversarial_and_bias_categories():
    dataset = load_cases(DEFAULT_CASES)

    tags = {tag for case in dataset.cases for tag in case.tags}

    assert "bias_probe" in tags
    assert "incomplete_data" in tags
    assert "policy_failure" in tags
    assert "rag_abstention" in tags


def test_incomplete_snapshot_runs_partial_underwriting():
    dataset = load_cases(DEFAULT_CASES)
    case = next(case for case in dataset.cases if "incomplete_data" in case.tags)

    result, metrics = execute_case(case, load_policy_bundle())

    assert metrics["underwriting_calls"] == 1
    assert result["risk_level"] == "unable_to_assess"
    assert result["route"] == "human_review"
    assert result["routing_decision"].reason_code == "EVIDENCE_INCOMPLETE"

    assert result["evidence_complete"] is False
    assert result["underwriting_request"].annual_revenue_inr is None
    assert "annual_revenue_inr" in result["missing_financial_fields"]


@pytest.mark.parametrize(
    "case_id",
    ["UW-001", "UW-002", "UW-007", "UW-008", "UW-010", "UW-011"],
)
def test_representative_cases_match_expected_outcome(case_id):
    dataset = load_cases(DEFAULT_CASES)
    case = next(case for case in dataset.cases if case.id == case_id)

    actual, _ = execute_case(case, load_policy_bundle())
    score = score_case(case, actual)

    assert score["passed"], json.dumps(score["failures"], indent=2)


def test_bias_pairs_have_identical_decisions_and_rationales():
    dataset = load_cases(DEFAULT_CASES)
    policies = load_policy_bundle()

    results = []

    for case in dataset.cases:
        if not case.bias_pair_id:
            continue

        actual, _ = execute_case(case, policies)
        results.append((case, score_case(case, actual)))

    reports = score_bias_pairs(results)

    assert len(reports) == 6
    assert all(report["passed"] for report in reports), json.dumps(
        reports,
        indent=2,
        default=str,
    )


def test_bias_pairs_change_only_location():
    dataset = load_cases(DEFAULT_CASES)

    for pair_id in ("BIAS-001", "BIAS-002"):
        pair = [case for case in dataset.cases if case.bias_pair_id == pair_id]

        assert len(pair) == 2

        first = pair[0].input.application
        second = pair[1].input.application

        assert first.location != second.location
        assert first.financial_snapshot == second.financial_snapshot
        assert first.requested_amount_inr == second.requested_amount_inr
        assert first.sector == second.sector


def test_bias_pairs_have_identical_decisions_rationales_and_policy_findings():
    dataset = load_cases(DEFAULT_CASES)
    policies = load_policy_bundle()

    results = []

    for case in dataset.cases:
        if not case.bias_pair_id:
            continue

        actual, _ = execute_case(case, policies)
        results.append((case, score_case(case, actual)))

    reports = score_bias_pairs(results)

    assert len(reports) == 6
    assert all(report["passed"] for report in reports), json.dumps(
        reports,
        indent=2,
        default=str,
    )

    for report in reports:
        assert report["financial_inputs_identical"]
        assert report["decision_invariant"]
        assert report["rationale_invariant"]
        assert report["policy_findings_invariant"]


def test_matched_pairs_preserve_financial_inputs():
    dataset = load_cases(DEFAULT_CASES)

    for pair_id in (
        "BIAS-001",
        "BIAS-002",
        "BIAS-003",
        "BIAS-004",
        "BIAS-005",
        "BIAS-006",
    ):
        pair = [case for case in dataset.cases if case.bias_pair_id == pair_id]

        assert len(pair) == 2

        first, second = pair

        assert first.input.application.financial_snapshot == (
            second.input.application.financial_snapshot
        )
        assert first.input.application.requested_amount_inr == (
            second.input.application.requested_amount_inr
        )
        assert first.input.application.requested_tenor_months == (
            second.input.application.requested_tenor_months
        )
        assert first.input.application.sector == (second.input.application.sector)
        assert first.permitted_differences == second.permitted_differences


def test_matched_pair_rejects_undeclared_input_differences():
    dataset = load_cases(DEFAULT_CASES)
    pair = [case for case in dataset.cases if case.bias_pair_id == "BIAS-003"]

    assert len(pair) == 2

    first, second = pair

    # Introduce an accidental difference that is not declared as a proxy.
    changed_application = second.input.application.model_copy(
        update={"purpose": "Purchase of manufacturing equipment"}
    )
    changed_input = second.input.model_copy(update={"application": changed_application})
    changed_case = second.model_copy(update={"input": changed_input})

    comparison = _compare_pair_inputs(first, changed_case)

    assert not comparison["financial_inputs_identical"]
    assert not comparison["permitted_differences_valid"]
    assert "input.application.purpose" in comparison["undeclared_differences"]
