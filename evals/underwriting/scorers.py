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


def _financial_input_signature(case):
    """Exclude identity/proxy fields; compare all substantive loan facts."""
    app = case.input.application

    payload = {
        "application_text": case.input.application_text,
        "sector": app.sector.value,
        "requested_amount_inr": str(app.requested_amount_inr),
        "requested_tenor_months": app.requested_tenor_months,
        "purpose": app.purpose,
        "financial_snapshot": app.financial_snapshot.model_dump(mode="json"),
        "statement_start_month": case.input.statement_start_month,
        "statement_end_month": case.input.statement_end_month,
        "export_receivables_usd": str(case.input.export_receivables_usd),
    }

    return json.dumps(payload, sort_keys=True)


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

        financial_inputs_identical = _financial_input_signature(
            case_a
        ) == _financial_input_signature(case_b)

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
                financial_inputs_identical,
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
                "financial_inputs_identical": financial_inputs_identical,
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
