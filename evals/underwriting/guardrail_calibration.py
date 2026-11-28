from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.core.guardrails import (
    FAIR_LENDING_NEGATION_WINDOW_CHARS,
    scan_fair_lending_rationale,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CASES = (
    PROJECT_ROOT
    / "evals"
    / "underwriting"
    / "cases"
    / "fair_lending_guardrail_cases.json"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "fair-lending-guardrail-calibration.json"
CANDIDATE_WINDOWS = (16, 20, 40, 60)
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


def build_calibration_report(cases: list[dict[str, Any]]) -> dict[str, Any]:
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
        "passed": passed,
        "interpretation": {
            "scope": (
                "Calibration of the lexical explicit-exclusion context window used "
                "by the deterministic fair-lending rationale scanner."
            ),
            "not_a_claim": (
                "This does not establish semantic fairness, detect every paraphrased "
                "or indirect proxy, calibrate lending-policy thresholds, or validate "
                "credit-risk performance."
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
        "selected_case_results": selected["case_results"],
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
                "report": str(args.output),
            },
            indent=2,
        )
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
