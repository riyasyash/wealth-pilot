from __future__ import annotations

import argparse
import json
import logging

from datetime import datetime, timezone
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver

from app.graphs.underwriting import (
    build_underwriting_graph,
    invoke_underwriting_graph,
)
from app.policies.loader import load_policy_bundle

from evals.underwriting.adapters import (
    CaseDocumentRAGAdapter,
    CaseIntakeAdapter,
    CaseUnderwritingSessionAdapter,
)
from evals.underwriting.schema import UnderwritingGoldenSet
from evals.underwriting.scorers import (
    score_bias_pairs,
    score_case,
    summarize_results,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CASES = PROJECT_ROOT / "evals" / "underwriting" / "cases" / "golden_cases.json"

logger = logging.getLogger(__name__)


def load_cases(path: Path) -> UnderwritingGoldenSet:
    dataset = UnderwritingGoldenSet.model_validate_json(
        path.read_text(encoding="utf-8")
    )
    return dataset


def execute_case(case, policies):
    intake = CaseIntakeAdapter(case)

    rag = CaseDocumentRAGAdapter(abstained=case.signals.rag_abstained)

    underwriting = CaseUnderwritingSessionAdapter(case)

    graph = build_underwriting_graph(
        intake_agent=intake,
        document_rag=rag,
        underwriting_session=underwriting,
        policies=policies,
        checkpointer=InMemorySaver(),
    )

    app = case.input.application

    state = {
        "application_text": case.input.application_text,
        "application_id": app.application_id,
        "applicant_id": app.applicant_id,
        "channel": case.input.channel,
        "owner_id": case.input.owner_id,
        "thread_id": f"underwriting-eval-{case.id}",
        "statement_start_month": case.input.statement_start_month,
        "statement_end_month": case.input.statement_end_month,
        "export_receivables_usd": (case.input.export_receivables_usd),
    }

    result = invoke_underwriting_graph(graph, state)

    return result, {
        "intake_calls": len(intake.calls),
        "rag_calls": len(rag.calls),
        "underwriting_calls": len(underwriting.calls),
    }


def run_evaluation(dataset_path: Path) -> dict:
    dataset = load_cases(dataset_path)
    policies = load_policy_bundle()

    case_reports = []
    case_results = []
    execution_errors = []

    for index, case in enumerate(dataset.cases, start=1):
        logger.info(
            "Running case %d/%d: %s",
            index,
            len(dataset.cases),
            case.id,
        )

        try:
            actual, adapter_metrics = execute_case(case, policies)

            score = score_case(case, actual)

            score["adapter_metrics"] = adapter_metrics

            case_reports.append(score)
            case_results.append((case, score))

        except Exception as exc:
            logger.exception("Evaluation failed for %s", case.id)

            execution_errors.append(
                {
                    "case_id": case.id,
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                }
            )

    bias_reports = score_bias_pairs(case_results)

    summary = summarize_results(case_reports)

    bias_passed = sum(report["passed"] for report in bias_reports)

    summary.update(
        {
            "execution_errors": len(execution_errors),
            "bias_pairs": len(bias_reports),
            "bias_pairs_passed": bias_passed,
            "bias_pairs_failed": len(bias_reports) - bias_passed,
        }
    )

    return {
        "schema_version": "1.0",
        "evaluation_type": "underwriting_workflow",
        "dataset_version": dataset.version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "cases": case_reports,
        "bias_pairs": bias_reports,
        "execution_errors": execution_errors,
    }


def build_parser():
    parser = argparse.ArgumentParser(
        description="Evaluate the Wealth Pilot underwriting workflow."
    )

    parser.add_argument(
        "--cases",
        type=Path,
        default=DEFAULT_CASES,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    return parser


def main():
    logging.basicConfig(level=logging.INFO)

    args = build_parser().parse_args()

    report = run_evaluation(args.cases)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )

    print(json.dumps(report["summary"], indent=2))

    if (
        report["summary"]["failed"]
        or report["summary"]["execution_errors"]
        or report["summary"]["bias_pairs_failed"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
