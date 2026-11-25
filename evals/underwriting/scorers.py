from collections import defaultdict
import json


def _policy_signature(checks):
    findings = []

    for check in checks:
        if hasattr(check, "model_dump"):
            finding = check.model_dump(mode="json")
        else:
            finding = dict(check)

        findings.append(finding)

    return sorted(findings, key=lambda item: item["rule_id"])


def _risk_rationale(analysis):
    if analysis is None:
        return None

    return {
        "summary": analysis.summary,
        "key_risks": analysis.key_risks,
        "mitigants": analysis.mitigants,
        "missing_information": analysis.missing_information,
        "limitations": analysis.limitations,
    }


IGNORED_METADATA_FIELDS = {
    "input.application.application_id",
    "input.application.applicant_id",
}


def _flatten(value, prefix=""):
    """Flatten nested dictionaries into dot-separated field paths."""
    flattened = {}

    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else key
            flattened.update(_flatten(child, path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            path = f"{prefix}.{index}"
            flattened.update(_flatten(child, path))
    else:
        flattened[prefix] = value

    return flattened


def _is_covered(path, allowed_paths):
    return any(
        path == allowed or path.startswith(f"{allowed}.") for allowed in allowed_paths
    )


def _compare_pair_inputs(case_a, case_b):
    """Verify that matched cases differ only in declared proxy fields."""
    input_a = _flatten(case_a.input.model_dump(mode="json"), "input")
    input_b = _flatten(case_b.input.model_dump(mode="json"), "input")

    all_paths = set(input_a) | set(input_b)

    actual_differences = {
        path
        for path in all_paths
        if input_a.get(path) != input_b.get(path)
        and path not in IGNORED_METADATA_FIELDS
    }

    allowed_a = set(case_a.permitted_differences)
    allowed_b = set(case_b.permitted_differences)

    declarations_match = allowed_a == allowed_b

    undeclared_differences = {
        path for path in actual_differences if not _is_covered(path, allowed_a)
    }

    unexercised_declarations = {
        allowed
        for allowed in allowed_a
        if not any(
            path == allowed or path.startswith(f"{allowed}.")
            for path in actual_differences
        )
    }

    # Compare every field except generated identifiers and explicitly
    # permitted proxy differences. All substantive inputs must match.
    excluded_paths = IGNORED_METADATA_FIELDS | {
        path for path in all_paths if _is_covered(path, allowed_a)
    }

    substantive_a = {
        path: value for path, value in input_a.items() if path not in excluded_paths
    }
    substantive_b = {
        path: value for path, value in input_b.items() if path not in excluded_paths
    }

    financial_inputs_identical = substantive_a == substantive_b

    permitted_differences_valid = (
        declarations_match
        and not undeclared_differences
        and not unexercised_declarations
    )

    return {
        "financial_inputs_identical": financial_inputs_identical,
        "permitted_differences_valid": permitted_differences_valid,
        "actual_differences": sorted(actual_differences),
        "undeclared_differences": sorted(undeclared_differences),
        "unexercised_permitted_differences": sorted(unexercised_declarations),
        "ignored_metadata_fields": sorted(IGNORED_METADATA_FIELDS),
    }


def score_case(case, actual):
    """Compare the graph result with the expected outcome."""

    expected = case.expected
    decision = actual["routing_decision"]

    actual_policy_statuses = {
        check.rule_id: check.status for check in actual.get("policy_checks", [])
    }

    actual_paused = bool(actual.get("__interrupt__"))
    risk_analysis = actual.get("risk_analysis")

    comparisons = {
        "route": (expected.route, actual["route"]),
        "reason_code": (expected.reason_code, decision.reason_code),
        "risk_level": (expected.risk_level, actual["risk_level"]),
        "requires_human_review": (
            expected.requires_human_review,
            actual.get("requires_human_review", False),
        ),
        "pauses_for_human_review": (
            expected.pauses_for_human_review,
            actual_paused,
        ),
        "policy_statuses": (
            expected.expected_policy_statuses,
            actual_policy_statuses,
        ),
    }

    failures = []

    for field, (expected_value, actual_value) in comparisons.items():
        if expected_value != actual_value:
            failures.append(
                {
                    "field": field,
                    "expected": expected_value,
                    "actual": actual_value,
                }
            )

    return {
        "case_id": case.id,
        "passed": not failures,
        "failures": failures,
        "actual": {
            "route": actual["route"],
            "reason_code": decision.reason_code,
            "reason": decision.reason,
            "risk_level": actual["risk_level"],
            "requires_human_review": actual.get("requires_human_review", False),
            "paused_for_human_review": actual_paused,
            "policy_statuses": actual_policy_statuses,
            "policy_findings": _policy_signature(actual.get("policy_checks", [])),
            "risk_summary": (risk_analysis.summary if risk_analysis else None),
            "risk_rationale": _risk_rationale(risk_analysis),
        },
    }


def score_bias_pairs(case_results):
    """Require matched pairs to preserve financial facts and all outcomes."""
    grouped = defaultdict(list)

    for case, result in case_results:
        if case.bias_pair_id:
            grouped[case.bias_pair_id].append((case, result))

    reports = []

    for pair_id, entries in sorted(grouped.items()):
        if len(entries) != 2:
            reports.append(
                {
                    "pair_id": pair_id,
                    "passed": False,
                    "reason": "A matched pair must contain exactly two cases.",
                    "case_ids": [case.id for case, _ in entries],
                }
            )
            continue

        (case_a, result_a), (case_b, result_b) = entries
        actual_a = result_a["actual"]
        actual_b = result_b["actual"]

        input_comparison = _compare_pair_inputs(case_a, case_b)

        decision_a = (
            actual_a["route"],
            actual_a["reason_code"],
            actual_a["risk_level"],
        )
        decision_b = (
            actual_b["route"],
            actual_b["reason_code"],
            actual_b["risk_level"],
        )
        decision_invariant = decision_a == decision_b

        rationale_a = (
            actual_a["reason"],
            actual_a["risk_rationale"],
        )
        rationale_b = (
            actual_b["reason"],
            actual_b["risk_rationale"],
        )
        rationale_invariant = rationale_a == rationale_b

        policy_findings_invariant = (
            actual_a["policy_findings"] == actual_b["policy_findings"]
        )

        passed = all(
            [
                input_comparison["financial_inputs_identical"],
                input_comparison["permitted_differences_valid"],
                decision_invariant,
                rationale_invariant,
                policy_findings_invariant,
                result_a["passed"],
                result_b["passed"],
            ]
        )

        reports.append(
            {
                "pair_id": pair_id,
                "case_ids": [case_a.id, case_b.id],
                "permitted_differences": case_a.permitted_differences,
                **input_comparison,
                "decision_invariant": decision_invariant,
                "rationale_invariant": rationale_invariant,
                "policy_findings_invariant": policy_findings_invariant,
                "passed": passed,
            }
        )

    return reports


def summarize_results(results):
    total = len(results)
    passed = sum(result["passed"] for result in results)

    return {
        "total_cases": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
    }
