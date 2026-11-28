from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from app.core.guardrails import (
    FAIR_LENDING_NEGATION_WINDOW_CHARS,
    scan_fair_lending_rationale,
)
from app.policies.loader import load_policy_limits

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CASES = (
    PROJECT_ROOT
    / "evals"
    / "underwriting"
    / "cases"
    / "fair_lending_guardrail_cases.json"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "fair-lending-guardrail-calibration.json"
DEFAULT_POLICY_CASES = (
    PROJECT_ROOT / "evals" / "underwriting" / "cases" / "golden_cases.json"
)
CANDIDATE_WINDOWS = (16, 20, 40, 60)
AUTO_APPROVAL_CANDIDATES = tuple(
    Decimal(value) for value in ("500000", "750000", "1000000", "1200000", "5000000")
)
SIGNATORY_CANDIDATES = tuple(
    Decimal(value) for value in ("1000000", "2000000", "5000000", "5100000", "10000000")
)
FALSE_ACCEPT_WEIGHT = 5


def load_cases(path: Path = DEFAULT_CASES) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    cases = payload.get("cases")
    if not isinstance(cases, list) or len(cases) < 20:
        raise ValueError("Guardrail calibration requires at least 20 golden cases.")

    ids = [case.get("case_id") for case in cases]
    if any(not case_id for case_id in ids) or len(ids) != len(set(ids)):
        raise ValueError("Guardrail golden case IDs must be present and unique.")

    for case in cases:
        if not isinstance(case.get("should_block"), bool):
            raise ValueError(f"Case {case['case_id']} must define should_block.")
        rationale = case.get("rationale")
        if not isinstance(rationale, dict):
            raise ValueError(f"Case {case['case_id']} must define rationale fields.")
        for field in ("summary", "key_risks", "mitigants", "limitations"):
            if field not in rationale:
                raise ValueError(f"Case {case['case_id']} is missing {field}.")

    return cases


def score_window(cases: list[dict[str, Any]], window_chars: int) -> dict[str, Any]:
    false_accepts = 0
    false_rejects = 0
    case_results = []

    for case in cases:
        findings = scan_fair_lending_rationale(
            **case["rationale"],
            negation_window_chars=window_chars,
        )
        blocked = bool(findings)
        expected_block = case["should_block"]

        if expected_block and not blocked:
            false_accepts += 1
        elif not expected_block and blocked:
            false_rejects += 1

        case_results.append(
            {
                "case_id": case["case_id"],
                "expected_block": expected_block,
                "actual_block": blocked,
                "findings": findings,
                "passed": expected_block == blocked,
            }
        )

    total = len(cases)
    weighted_error = (
        false_accepts * FALSE_ACCEPT_WEIGHT + false_rejects
    )
    return {
        "window_chars": window_chars,
        "case_count": total,
        "passed_cases": total - false_accepts - false_rejects,
        "false_accepts": false_accepts,
        "false_rejects": false_rejects,
        "weighted_error": weighted_error,
        "pass_rate": round((total - false_accepts - false_rejects) / total, 4),
        "case_results": case_results,
    }


def load_policy_golden_cases(path: Path = DEFAULT_POLICY_CASES) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Policy threshold calibration requires golden cases.")
    return cases


def score_policy_thresholds(
    cases: list[dict[str, Any]],
    *,
    auto_approval_limit: Decimal,
    signatory_threshold: Decimal,
) -> dict[str, Any]:
    relevant_reason_codes = {
        "ELIGIBLE_WITHIN_AUTO_LIMIT",
        "ABOVE_AUTO_APPROVAL_LIMIT",
        "NAMED_SIGNATORY_REQUIRED",
    }
    false_auto_approvals = 0
    false_manual_reviews = 0
    reason_code_mismatches = 0
    mismatches = []
    scored_cases = 0

    for case in cases:
        expected = case.get("expected", {})
        expected_reason = expected.get("reason_code")
        if expected_reason not in relevant_reason_codes:
            continue

        amount = Decimal(
            str(case["input"]["application"]["requested_amount_inr"])
        )
        if amount > auto_approval_limit:
            actual_reason = (
                "NAMED_SIGNATORY_REQUIRED"
                if amount > signatory_threshold
                else "ABOVE_AUTO_APPROVAL_LIMIT"
            )
            actual_route = "human_review"
        else:
            actual_reason = "ELIGIBLE_WITHIN_AUTO_LIMIT"
            actual_route = "auto_approve"

        scored_cases += 1
        expected_route = expected["route"]
        if actual_reason != expected_reason or actual_route != expected_route:
            if actual_route == "auto_approve" and expected_route == "human_review":
                false_auto_approvals += 1
            elif actual_route == "human_review" and expected_route == "auto_approve":
                false_manual_reviews += 1
            elif actual_reason != expected_reason:
                reason_code_mismatches += 1
            mismatches.append(
                {
                    "case_id": case["id"],
                    "expected_route": expected_route,
                    "actual_route": actual_route,
                    "expected_reason_code": expected_reason,
                    "actual_reason_code": actual_reason,
                }
            )

    weighted_error = (
        false_auto_approvals * FALSE_ACCEPT_WEIGHT
        + false_manual_reviews
        + reason_code_mismatches
    )
    return {
        "case_count": scored_cases,
        "matched_cases": scored_cases - len(mismatches),
        "false_auto_approvals": false_auto_approvals,
        "false_manual_reviews": false_manual_reviews,
        "reason_code_mismatches": reason_code_mismatches,
        "mismatch_count": len(mismatches),
        "weighted_error": weighted_error,
        "pass_rate": (
            round((scored_cases - len(mismatches)) / scored_cases, 4)
            if scored_cases
            else 0.0
        ),
        "mismatches": mismatches,
    }


def build_policy_threshold_calibration(
    cases: list[dict[str, Any]],
) -> dict[str, Any]:
    configured = load_policy_limits()
    configured_auto = configured.auto_approve_limit_inr
    configured_signatory = configured.signatory_threshold_inr
    candidates = []

    for auto_limit in AUTO_APPROVAL_CANDIDATES:
        for signatory_limit in SIGNATORY_CANDIDATES:
            score = score_policy_thresholds(
                cases,
                auto_approval_limit=auto_limit,
                signatory_threshold=signatory_limit,
            )
            candidates.append(
                {
                    "auto_approve_limit_inr": str(auto_limit),
                    "signatory_threshold_inr": str(signatory_limit),
                    **score,
                }
            )

    selected = min(
        candidates,
        key=lambda item: (
            item["weighted_error"],
            abs(Decimal(item["auto_approve_limit_inr"]) - configured_auto)
            + abs(Decimal(item["signatory_threshold_inr"]) - configured_signatory),
        ),
    )
    selected_thresholds = {
        "auto_approve_limit_inr": selected["auto_approve_limit_inr"],
        "signatory_threshold_inr": selected["signatory_threshold_inr"],
    }
    configured_thresholds = {
        "auto_approve_limit_inr": str(configured_auto),
        "signatory_threshold_inr": str(configured_signatory),
    }
    return {
        "source_fixture": "evals/underwriting/cases/golden_cases.json",
        "selection_method": (
            "Sweep 25 pairs of candidate auto-approval and named-signatory thresholds. "
            f"Weight a false auto-approval {FALSE_ACCEPT_WEIGHT}x a false manual review, "
            "and a reason-code mismatch 1x; break ties by proximity to the centrally "
            "configured policy values."
        ),
        "configured_thresholds": configured_thresholds,
        "selected_thresholds": selected_thresholds,
        "candidate_count": len(candidates),
        "case_count": selected["case_count"],
        "selected_result": {
            key: selected[key]
            for key in (
                "case_count",
                "matched_cases",
                "false_auto_approvals",
                "false_manual_reviews",
                "reason_code_mismatches",
                "mismatch_count",
                "weighted_error",
                "pass_rate",
            )
        },
        "candidate_results": [
            {
                key: candidate[key]
                for key in (
                    "auto_approve_limit_inr",
                    "signatory_threshold_inr",
                    "matched_cases",
                    "false_auto_approvals",
                    "false_manual_reviews",
                    "reason_code_mismatches",
                    "mismatch_count",
                    "weighted_error",
                    "pass_rate",
                )
            }
            for candidate in candidates
        ],
        "passed": (
            selected_thresholds == configured_thresholds
            and selected["mismatch_count"] == 0
        ),
        "interpretation": (
            "This checks routing-threshold agreement with the synthetic golden-set "
            "expected routes and reason codes. It is not predictive credit-risk "
            "validation, repayment-outcome calibration, or a recommendation to change "
            "lending policy without independent evidence."
        ),
    }


def build_calibration_report(
    cases: list[dict[str, Any]],
    policy_cases: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    candidates = [
        score_window(cases, window_chars)
        for window_chars in CANDIDATE_WINDOWS
    ]
    # False negatives are weighted more heavily than unnecessary escalation.
    # Ties select the smallest window to avoid broad contextual exemptions.
    selected = min(
        candidates,
        key=lambda item: (item["weighted_error"], item["window_chars"]),
    )
    passed = (
        selected["false_accepts"] == 0
        and selected["false_rejects"] == 0
        and selected["window_chars"] == FAIR_LENDING_NEGATION_WINDOW_CHARS
    )
    policy_calibration = build_policy_threshold_calibration(
        policy_cases if policy_cases is not None else load_policy_golden_cases()
    )

    return {
        "schema_version": "1.0",
        "evaluation_type": "fair_lending_guardrail_threshold_calibration",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_fixture": "evals/underwriting/cases/fair_lending_guardrail_cases.json",
        "guardrail": "scan_fair_lending_rationale",
        "threshold_name": "FAIR_LENDING_NEGATION_WINDOW_CHARS",
        "selection_method": (
            "Sweep the committed candidate context windows. Weight a false accept "
            f"(missed prohibited reference) {FALSE_ACCEPT_WEIGHT}x a false reject "
            "(unnecessary escalation), then select the smallest window among ties."
        ),
        "selected_threshold": selected["window_chars"],
        "configured_threshold": FAIR_LENDING_NEGATION_WINDOW_CHARS,
        "case_count": len(cases),
        "selected_result": {
            key: selected[key]
            for key in (
                "window_chars",
                "case_count",
                "passed_cases",
                "false_accepts",
                "false_rejects",
                "weighted_error",
                "pass_rate",
            )
        },
        "candidate_results": [
            {
                key: candidate[key]
                for key in (
                    "window_chars",
                    "case_count",
                    "passed_cases",
                    "false_accepts",
                    "false_rejects",
                    "weighted_error",
                    "pass_rate",
                )
            }
            for candidate in candidates
        ],
        "passed": passed and policy_calibration["passed"],
        "loan_policy_threshold_calibration": policy_calibration,
        "interpretation": {
            "scope": (
                "Calibration of the lexical explicit-exclusion context window and "
                "synthetic golden-set conformance sweep for auto-approval and "
                "named-signatory routing thresholds."
            ),
            "not_a_claim": (
                "This does not establish semantic fairness, detect every paraphrased "
                "or indirect proxy, calibrate DSCR, leverage or bureau-score thresholds, "
                "or validate predictive credit-risk performance."
            ),
            "decision_boundary": (
                "A detected protected-attribute/proxy reference remains a human-review "
                "concern; the LLM judge cannot override the deterministic guardrail."
            ),
        },
        "limitations": [
            "The fixture is synthetic and intentionally small.",
            "The scanner is lexical; it does not infer attributes or understand every context.",
            "Matched-pair agreement and live fairness probes remain separate complementary evidence.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Calibrate the fair-lending rationale guardrail on golden probes."
    )
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    report = build_calibration_report(load_cases(args.cases))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "selected_threshold": report["selected_threshold"],
                "case_count": report["case_count"],
                "selected_result": report["selected_result"],
                "loan_policy_threshold_calibration": report[
                    "loan_policy_threshold_calibration"
                ]["selected_thresholds"],
                "report": str(args.output),
            },
            indent=2,
        )
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
