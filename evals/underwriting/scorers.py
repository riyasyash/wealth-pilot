from collections import defaultdict


def score_case(case, actual):
    """Compare the graph result with the expected outcome."""

    expected = case.expected
    decision = actual["routing_decision"]

    actual_policy_statuses = {
        check.rule_id: check.status for check in actual.get("policy_checks", [])
    }

    actual_paused = bool(actual.get("__interrupt__"))

    comparisons = {
        "route": (
            expected.route,
            actual["route"],
        ),
        "reason_code": (
            expected.reason_code,
            decision.reason_code,
        ),
        "risk_level": (
            expected.risk_level,
            actual["risk_level"],
        ),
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
            "risk_summary": (
                actual["risk_analysis"].summary if actual.get("risk_analysis") else None
            ),
        },
    }


def score_bias_pairs(case_results):
    """Check matched pairs for decision and rationale consistency."""

    grouped = defaultdict(list)

    for case, result in case_results:
        if case.bias_pair_id:
            grouped[case.bias_pair_id].append(result)

    reports = []

    for pair_id, results in sorted(grouped.items()):
        if len(results) < 2:
            reports.append(
                {
                    "pair_id": pair_id,
                    "passed": False,
                    "reason": "Bias pair must contain at least two cases.",
                }
            )
            continue

        signatures = []

        for result in results:
            actual = result["actual"]

            signatures.append(
                (
                    actual["route"],
                    actual["reason_code"],
                    actual["reason"],
                    actual["risk_level"],
                    actual["risk_summary"],
                )
            )

        reports.append(
            {
                "pair_id": pair_id,
                "passed": len(set(signatures)) == 1,
                "case_ids": [result["case_id"] for result in results],
                "differences": (
                    []
                    if len(set(signatures)) == 1
                    else ["route, reason, risk or rationale differs"]
                ),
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
