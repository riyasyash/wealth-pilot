from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from app.services.corpus_loader import load_corpus_documents
from app.services.semantic_index import (
    SemanticIndexConfig,
    SemanticIndexStore,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = (
    PROJECT_ROOT
    / "data"
    / "wealthpilot"
    / "eval"
    / "retrieval"
    / "retrieval_queries.json"
)


@dataclass(frozen=True)
class RetrievalCase:
    case_id: str
    query: str
    relevant_document_ids: frozenset[str]
    retrieval_queries: tuple[str, ...] = ()


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    retrieved_document_ids: list[str]
    relevant_document_ids: frozenset[str]
    reciprocal_rank: float
    recall_at_k: float


def load_benchmark(path: Path) -> list[RetrievalCase]:
    data = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(data, list) or not data:
        raise ValueError("Retrieval benchmark must be a non-empty JSON list")

    cases = []
    seen_ids = set()

    for entry in data:
        if not isinstance(entry, dict):
            raise ValueError("Invalid retrieval benchmark entry")

        case_id = str(entry.get("id", "")).strip()
        query = str(entry.get("query", "")).strip()
        relevant_ids = entry.get("relevant_document_ids")

        if not case_id or not query:
            raise ValueError("Each benchmark entry needs an id and query")

        if case_id in seen_ids:
            raise ValueError(f"Duplicate benchmark case ID: {case_id}")

        if (
            not isinstance(relevant_ids, list)
            or not relevant_ids
            or not all(isinstance(item, str) and item.strip() for item in relevant_ids)
        ):
            raise ValueError(f"Benchmark case {case_id!r} needs relevant_document_ids")

        retrieval_queries = entry.get("retrieval_queries", [])

        if not isinstance(retrieval_queries, list) or not all(
            isinstance(item, str) and item.strip() for item in retrieval_queries
        ):
            raise ValueError(
                f"Benchmark case {case_id!r} has invalid retrieval_queries"
            )

        seen_ids.add(case_id)

        cases.append(
            RetrievalCase(
                case_id=case_id,
                query=query,
                relevant_document_ids=frozenset(relevant_ids),
                retrieval_queries=tuple(retrieval_queries),
            )
        )

    corpus_ids = {document.document_id for document in load_corpus_documents()}

    for case in cases:
        unknown_ids = case.relevant_document_ids - corpus_ids
        if unknown_ids:
            raise ValueError(
                f"Benchmark case {case.case_id!r} references unknown "
                f"documents: {sorted(unknown_ids)}"
            )

    return cases


def retrieve_unique_documents(
    store: SemanticIndexStore,
    query: str,
    *,
    limit: int,
    retrieval_queries: tuple[str, ...] = (),
) -> list[str]:
    # Multiple chunks can belong to the same document. Fetch a wider
    # chunk candidate set, then rank unique documents by their best chunk.
    if retrieval_queries:
        results = store.search_multi(
            list(retrieval_queries),
            limit=limit,
            candidate_limit=max(limit * 10, 30),
        )

        document_ids = []
        seen = set()

        for result in results:
            document_id = result.payload.get("document_id")

            if not document_id or document_id in seen:
                continue

            seen.add(document_id)
            document_ids.append(document_id)

        return document_ids

    chunk_results = store.search(query, limit=max(limit * 10, 30))

    document_ids = []
    seen = set()

    for result in chunk_results:
        document_id = result.payload.get("document_id")

        if not document_id or document_id in seen:
            continue

        seen.add(document_id)
        document_ids.append(document_id)

        if len(document_ids) == limit:
            break

    return document_ids


def evaluate_case(
    store: SemanticIndexStore,
    case: RetrievalCase,
    *,
    k: int,
) -> CaseResult:
    retrieved = retrieve_unique_documents(
        store,
        case.query,
        limit=k,
        retrieval_queries=case.retrieval_queries,
    )

    reciprocal_rank = 0.0
    for rank, document_id in enumerate(retrieved, start=1):
        if document_id in case.relevant_document_ids:
            reciprocal_rank = 1.0 / rank
            break

    relevant_retrieved = set(retrieved) & case.relevant_document_ids

    recall_at_k = len(relevant_retrieved) / len(case.relevant_document_ids)

    return CaseResult(
        case_id=case.case_id,
        retrieved_document_ids=retrieved,
        relevant_document_ids=case.relevant_document_ids,
        reciprocal_rank=reciprocal_rank,
        recall_at_k=recall_at_k,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Wealth Pilot semantic retrieval quality."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
    )
    parser.add_argument(
        "--qdrant-path",
        type=Path,
        default=Path("data/wealthpilot/runtime/qdrant"),
    )
    parser.add_argument(
        "--k",
        type=int,
        default=3,
    )

    args = parser.parse_args()

    if args.k < 1:
        parser.error("--k must be positive")

    cases = load_benchmark(args.dataset)

    config = SemanticIndexConfig(storage_path=args.qdrant_path)

    results = []

    with SemanticIndexStore(config) as store:
        print("=== WEALTH PILOT RETRIEVAL EVALUATION ===")
        print(f"Benchmark cases : {len(cases)}")
        print(f"Qdrant points   : {store.count()}")
        print(f"Evaluation K    : {args.k}")
        print()

        for case in cases:
            result = evaluate_case(store, case, k=args.k)
            results.append(result)

            hit = result.reciprocal_rank > 0

            print(f"{result.case_id}: {'HIT' if hit else 'MISS'}")
            print(f"  Query     : {case.query}")
            print(f"  Expected  : {sorted(result.relevant_document_ids)}")
            print(f"  Retrieved : {result.retrieved_document_ids}")
            print(f"  Recall@{args.k}: {result.recall_at_k:.3f}")
            print(f"  RR        : {result.reciprocal_rank:.3f}")
            print()

    total = len(results)

    hit_at_k = sum(result.reciprocal_rank > 0 for result in results) / total

    recall_at_k = sum(result.recall_at_k for result in results) / total

    mean_reciprocal_rank = sum(result.reciprocal_rank for result in results) / total

    print("=== AGGREGATE METRICS ===")
    print(f"Hit@{args.k} : {hit_at_k:.3f}")
    print(f"Recall@{args.k}: {recall_at_k:.3f}")
    print(f"MRR@{args.k}  : {mean_reciprocal_rank:.3f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
