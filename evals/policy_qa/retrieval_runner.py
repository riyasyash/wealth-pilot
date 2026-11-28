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
from app.services.financial_document_rag import DEFAULT_CANDIDATE_LIMIT
from app.services.query_expander import RetrievalQueryExpander
from app.services.semantic_index import (
    SemanticIndexConfig,
    SemanticIndexStore,
)

from evals.policy_qa.dataset import DEFAULT_DATASET, load_dataset
from evals.policy_qa.retrieval_scorers import (
    score_retrieval,
    summarize_retrieval_results,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_QDRANT_PATH = PROJECT_ROOT / "data" / "wealthpilot" / "runtime" / "qdrant"

RETRIEVAL_K = 5

logger = logging.getLogger(__name__)


def portable_report_path(path: Path) -> str:
    """Return a repository-relative path without leaking host filesystem paths."""
    resolved = path.expanduser().resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        # External paths are intentionally represented without host/user details.
        return f"external/{resolved.name}"


def build_parser():
    parser = argparse.ArgumentParser(
        description="Evaluate Wealth Pilot policy retrieval."
    )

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
    )

    parser.add_argument(
        "--enable-query-expansion",
        action="store_true",
    )

    return parser


def run_evaluation(
    *,
    dataset_path: Path,
    qdrant_path: Path,
    enable_query_expansion: bool = False,
) -> dict:
    cases = load_dataset(dataset_path)

    query_expander = None
    model_name = None

    if enable_query_expansion:
        config = LLMConfig.from_env()
        model_name = config.model
        query_expander = RetrievalQueryExpander(LLMClient(config))

    store_config = SemanticIndexConfig(
        storage_path=qdrant_path,
    )

    case_results = []
    execution_errors = []

    with SemanticIndexStore(store_config) as store:
        indexed_chunks = store.count()

        for index, case in enumerate(cases, start=1):
            logger.info(
                "Retrieving case %d/%d: %s",
                index,
                len(cases),
                case.id,
            )

            try:
                if query_expander is None:
                    results = store.search_hybrid_reranked(
                        case.question,
                        limit=RETRIEVAL_K,
                        candidate_limit=DEFAULT_CANDIDATE_LIMIT,
                    )
                else:
                    try:
                        queries = query_expander.expand(case.question)
                    except Exception as exc:
                        logger.warning(
                            "Query expansion failed; falling back to original "
                            "query: error_type=%s",
                            type(exc).__name__,
                        )
                        queries = [case.question]

                    if not queries:
                        queries = [case.question]

                    results = store.search_multi_hybrid_reranked(
                        queries,
                        limit=RETRIEVAL_K,
                        candidate_limit=DEFAULT_CANDIDATE_LIMIT,
                    )

                case_results.append(
                    score_retrieval(
                        case,
                        results,
                        k=RETRIEVAL_K,
                    )
                )

            except Exception as exc:
                logger.exception(
                    "Retrieval evaluation failed for case %s",
                    case.id,
                )
                execution_errors.append(
                    {
                        "case_id": case.id,
                        "error_type": type(exc).__name__,
                        "message": str(exc),
                    }
                )

    return {
        "schema_version": "1.0",
        "evaluation_type": "policy_retrieval_component",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": portable_report_path(dataset_path),
        "dataset_case_count": len(cases),
        "indexed_chunk_count": indexed_chunks,
        "query_expansion_enabled": enable_query_expansion,
        "query_expansion_model": model_name,
        "retrieval": {
            "method": (
                "multi_query_hybrid_rrf_reranked"
                if enable_query_expansion
                else "hybrid_rrf_reranked"
            ),
            "k": RETRIEVAL_K,
            "candidate_limit": DEFAULT_CANDIDATE_LIMIT,
        },
        "summary": summarize_retrieval_results(case_results),
        "results": case_results,
        "execution_errors": execution_errors,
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
            enable_query_expansion=args.enable_query_expansion,
        )

        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        args.output.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        print(json.dumps(report["summary"], indent=2))
        print(f"\nReport written to: {args.output}")

        return 1 if report["execution_errors"] else 0

    except Exception:
        logger.exception("Retrieval evaluation failed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
