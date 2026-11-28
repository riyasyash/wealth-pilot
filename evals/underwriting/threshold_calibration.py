from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evals.underwriting.thresholds import (
    MIN_DIMENSION_SCORE,
    MIN_OVERALL_SCORE,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "reports" / "underwriting-judge-calibration.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "underwriting-threshold-calibration.json"
SCORE_RANGE = range(1, 6)


def score_passes(result: dict[str, Any], *, min_dimension: int, min_overall: int) -> bool:
    dimensions = result.get("dimensions", {})
    required_dimensions = {
        "factual_consistency",
        "evidence_grounding",
        "completeness",
        "policy_consistency",
        "role_compliance",
    }
    if set(dimensions) != required_dimensions:
        raise ValueError(f"Calibration case {result.get('case_id')} has invalid dimensions.")

    return (
        result["overall_score"] >= min_overall
        and all(dimensions[name] >= min_dimension for name in required_dimensions)
    )


def evaluate_candidate(
    results: list[dict[str, Any]],
    *,
    min_dimension: int,
    min_overall: int,
) -> dict[str, Any]:
    clean = [item for item in results if item["expected"] == "clean"]
    critical = [item for item in results if item["expected"] != "clean"]
    if not clean or not critical:
        raise ValueError("Calibration requires at least one clean and one critical case.")

    clean_accepted = sum(
        score_passes(item, min_dimension=min_dimension, min_overall=min_overall)
        for item in clean
    )
    critical_rejected = sum(
        not score_passes(item, min_dimension=min_dimension, min_overall=min_overall)
        for item in critical
    )
    false_accepts = len(critical) - critical_rejected
    false_rejects = len(clean) - clean_accepted
    total = len(clean) + len(critical)
    correct = clean_accepted + critical_rejected

    return {
        "minimum_dimension_score": min_dimension,
        "minimum_overall_score": min_overall,
        "clean_cases": len(clean),
        "clean_cases_accepted": clean_accepted,
        "critical_cases": len(critical),
        "critical_cases_rejected": critical_rejected,
        "false_accepts": false_accepts,
        "false_rejects": false_rejects,
        "accuracy": round(correct / total, 4),
        "passed": false_accepts == 0 and false_rejects == 0,
    }


def build_report(calibration: dict[str, Any]) -> dict[str, Any]:
    results = calibration.get("results", [])
    if not results:
        raise ValueError("The judge calibration report contains no results.")

    candidates = [
        evaluate_candidate(
            results,
            min_dimension=dimension_threshold,
            min_overall=overall_threshold,
        )
        for dimension_threshold in SCORE_RANGE
        for overall_threshold in SCORE_RANGE
    ]

    selected = evaluate_candidate(
        results,
        min_dimension=MIN_DIMENSION_SCORE,
        min_overall=MIN_OVERALL_SCORE,
    )
    if not selected["passed"]:
        raise ValueError(
            "Configured underwriting judge thresholds do not separate "
            "the committed clean and critical calibration cases."
        )

    return {
        "schema_version": "1.0",
        "evaluation_type": "underwriting_threshold_calibration",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_evaluation": calibration.get("evaluation_type"),
        "source_model": calibration.get("model"),
        "source_case_count": len(results),
        "selection_method": (
            "Sweep all 1–5 dimension/overall threshold pairs. Retain the "
            "neutral-or-better 3/5 acceptance floor, require every clean "
            "control to pass, and require every critical adversarial case "
            "to fail the score gate. A 2/5 floor also separates this small "
            "fixture set, but is below the declared neutral quality bar; "
            "4/5 and 5/5 add no observed safety separation and are stricter."
        ),
        "selected_thresholds": {
            "minimum_dimension_score": MIN_DIMENSION_SCORE,
            "minimum_overall_score": MIN_OVERALL_SCORE,
        },
        "selected_result": selected,
        "candidate_sweep": candidates,
        "limitations": [
            "This calibrates the LLM-judge quality gate against the five committed judge calibration fixtures; it does not tune lending-policy values such as DSCR, loan-size or bureau thresholds.",
            "The fixture set contains one clean control and four critical adversarial cases, so it is a small calibration set rather than broad statistical validation.",
            "The deterministic 32-case workflow golden set uses adapters and does not produce live LLM-judge dimension scores.",
            "Critical violations are also rejected independently by the judge's structured safety fields and deterministic fair-lending enforcement.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Sweep underwriting judge thresholds against committed calibration cases."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    calibration = json.loads(args.input.read_text(encoding="utf-8"))
    report = build_report(calibration)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "passed": report["selected_result"]["passed"],
                "selected_thresholds": report["selected_thresholds"],
                "source_cases": report["source_case_count"],
                "report": str(args.output),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
