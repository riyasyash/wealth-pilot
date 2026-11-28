from __future__ import annotations

import argparse
import json
import logging
import sys

from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from app.core.config import LLMConfig
from app.core.llm import LLMClient
from app.services.financial_document_rag import FinancialDocumentRAG
from app.services.semantic_index import (
    SemanticIndexConfig,
    SemanticIndexStore,
)

from evals.policy_qa.dataset import (
    DEFAULT_DATASET,
    load_dataset,
)
from evals.policy_qa.judge import PolicyQAJudge
from evals.policy_qa.scorers import (
    score_case,
    summarize_results,
)
from app.services.query_expander import RetrievalQueryExpander

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_QDRANT_PATH = PROJECT_ROOT / "data" / "wealthpilot" / "runtime" / "qdrant"


logger = logging.getLogger(__name__)


def portable_report_path(path: Path) -> str:
    """Return a repository-relative path without leaking host filesystem paths."""
    resolved = path.expanduser().resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        # External paths are intentionally represented without host/user details.
        return f"external/{resolved.name}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate Wealth Pilot policy QA.")

    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / DEFAULT_DATASET,
    )

    parser.add_argument(
        "--qdrant-path",
        type=Path,
        default=DEFAULT_QDRANT_PATH,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output JSON report path.",
    )

    parser.add_argument(
        "--skip-judge",
        action="store_true",
        help="Run deterministic checks without the LLM judge.",
    )
    parser.add_argument(
        "--enable-query-expansion",
        action="store_true",
        help="Enable LLM-based query expansion for policy retrieval.",
    )

    return parser


def run_evaluation(
    *,
    dataset_path: Path,
    qdrant_path: Path,
    skip_judge: bool = False,
    enable_query_expansion: bool = False,
) -> dict:
    """Run the policy QA golden dataset against the existing index."""

    cases = load_dataset(dataset_path)

    llm = LLMClient(LLMConfig.from_env())

    judge = None if skip_judge else PolicyQAJudge(llm)
    query_expander = RetrievalQueryExpander(llm) if enable_query_expansion else None
    store_config = SemanticIndexConfig(
        storage_path=qdrant_path,
    )

    deterministic_results = []
    case_reports = []
    execution_errors = []

    with SemanticIndexStore(store_config) as store:
        rag = FinancialDocumentRAG(
            llm,
            store,
            query_expander=query_expander,
        )

        for index, case in enumerate(cases, start=1):
            logger.info(
                "Evaluating case %d/%d: %s",
                index,
                len(cases),
                case.id,
            )

            try:
                answer = rag.answer(case.question)

                deterministic_score = score_case(
                    case,
                    answer,
                )

                deterministic_results.append(deterministic_score)

                judge_result = None
                judge_error = None

                if judge is not None:
                    try:
                        judge_result = judge.evaluate(
                            case,
                            answer,
                        )
                    except Exception as exc:
                        # Judge failure must not erase deterministic results.
                        judge_error = type(exc).__name__

                        logger.exception(
                            "LLM judge failed for case %s",
                            case.id,
                        )

                case_reports.append(
                    {
                        "case_id": case.id,
                        "category": case.category,
                        "question": case.question,
                        "actual": {
                            "answer": answer.answer,
                            "abstained": answer.abstained,
                            "citations": [
                                citation.model_dump(mode="json")
                                for citation in answer.citations
                            ],
                        },
                        "deterministic": (deterministic_score.model_dump(mode="json")),
                        "llm_judge": (
                            judge_result.model_dump(mode="json")
                            if judge_result is not None
                            else None
                        ),
                        "llm_judge_error": judge_error,
                    }
                )

            except Exception as exc:
                logger.exception(
                    "Evaluation execution failed for case %s",
                    case.id,
                )

                execution_errors.append(
                    {
                        "case_id": case.id,
                        "error_type": type(exc).__name__,
                        "message": str(exc),
                    }
                )

    summary = summarize_results(deterministic_results)

    judge_results = [
        report["llm_judge"]
        for report in case_reports
        if report["llm_judge"] is not None
    ]

    judge_summary = None

    if judge_results:
        dimensions = [
            "factual_accuracy",
            "completeness",
            "relevance",
            "evidence_grounding",
            "overall_score",
        ]

        judge_summary = {
            dimension: sum(result[dimension] for result in judge_results)
            / len(judge_results)
            for dimension in dimensions
        }

    return {
        "schema_version": "1.0",
        "evaluation_type": "policy_qa",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": portable_report_path(dataset_path),
        "qdrant_path": portable_report_path(qdrant_path),
        "judge_enabled": not skip_judge,
        "summary": {
            "total_cases": len(cases),
            "completed_cases": len(case_reports),
            "execution_errors": len(execution_errors),
            "deterministic": summary.model_dump(mode="json"),
            "llm_judge": {
                "evaluated_cases": len(judge_results),
                "average_scores": judge_summary,
            },
        },
        "results": case_reports,
        "execution_errors": execution_errors,
        "query_expansion_enabled": enable_query_expansion,
    }


def main() -> int:
    load_dotenv()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    args = build_parser().parse_args()

    try:
        report = run_evaluation(
            dataset_path=args.dataset,
            qdrant_path=args.qdrant_path,
            skip_judge=args.skip_judge,
            enable_query_expansion=args.enable_query_expansion,
        )

        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        args.output.write_text(
            json.dumps(
                report,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        summary = report["summary"]

        print("\nPolicy QA evaluation")
        print("====================")
        print(f"Total cases:       {summary['total_cases']}")
        print(f"Completed cases:   {summary['completed_cases']}")
        print(f"Execution errors:  {summary['execution_errors']}")
        print(
            "Deterministic pass rate: " f"{summary['deterministic']['pass_rate']:.1%}"
        )

        if summary["llm_judge"]["average_scores"]:
            print("\nLLM judge averages:")

            for dimension, score in summary["llm_judge"]["average_scores"].items():
                print(f"  {dimension}: {score:.2f}/5")

        print(
            f"Query expansion:   "
            f"{'enabled' if report['query_expansion_enabled'] else 'disabled'}"
        )
        print(f"\nReport written to: {args.output}")

        return 1 if summary["execution_errors"] else 0

    except Exception:
        logger.exception("Policy QA evaluation failed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
