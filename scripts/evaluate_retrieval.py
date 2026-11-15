from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from app.services.corpus_loader import load_corpus_documents
from app.services.semantic_index import (
    SemanticIndexConfig,
    SemanticIndexStore,
    SearchResult,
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
    expected_evidence: tuple[str, ...] = ()


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    retrieved_document_ids: list[str]
    relevant_document_ids: frozenset[str]
    reciprocal_rank: float
    recall_at_k: float
    evidence_recall: float | None
    matched_evidence: tuple[str, ...]
    missing_evidence: tuple[str, ...]


def fuse_chunk_rankings(
    rankings: list[list[SearchResult]],
    *,
    rrf_k: int = 60,
) -> list[SearchResult]:
    """Fuse ranked chunk lists, deduplicating logical chunks."""
    fused_scores: dict[tuple[str, str], float] = {}
    result_by_key: dict[tuple[str, str], SearchResult] = {}

    for ranking in rankings:
        seen_in_ranking = set()
        logical_rank = 0

        for result in ranking:
            key = SemanticIndexStore._logical_chunk_key(result)

            if key in seen_in_ranking:
                continue

            seen_in_ranking.add(key)
            logical_rank += 1

            fused_scores[key] = fused_scores.get(key, 0.0) + (
                1.0 / (rrf_k + logical_rank)
            )
            result_by_key.setdefault(key, result)

    ranked_keys = sorted(
        fused_scores,
        key=lambda key: (-fused_scores[key], key[0], key[1]),
    )

    return [
        SearchResult(
            point_id=result_by_key[key].point_id,
            score=fused_scores[key],
            payload=result_by_key[key].payload,
        )
        for key in ranked_keys
    ]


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
        expected_evidence = entry.get("expected_evidence", [])

        if not isinstance(expected_evidence, list) or not all(
            isinstance(item, str) and item.strip() for item in expected_evidence
        ):
            raise ValueError(
                f"Benchmark case {case_id!r} has invalid expected_evidence"
            )

        seen_ids.add(case_id)

        cases.append(
            RetrievalCase(
                case_id=case_id,
                query=query,
                relevant_document_ids=frozenset(relevant_ids),
                retrieval_queries=tuple(retrieval_queries),
                expected_evidence=tuple(item.strip() for item in expected_evidence),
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


def retrieve_candidate_results(
    store: SemanticIndexStore,
    query: str,
    *,
    limit: int,
    retrieval_queries: tuple[str, ...] = (),
    retriever: str = "dense",
):
    candidate_limit = max(limit * 10, 30)

    if retriever == "dense":
        if retrieval_queries:
            return store.search_multi(
                list(retrieval_queries),
                limit=limit,
                candidate_limit=candidate_limit,
            )

        return store.search(query, limit=candidate_limit)

    if retriever == "bm25":
        queries = retrieval_queries or (query,)

        if len(queries) == 1:
            return store.search_bm25(
                queries[0],
                limit=candidate_limit,
            )

        rankings = [
            store.search_bm25(
                facet_query,
                limit=candidate_limit,
            )
            for facet_query in queries
        ]

        return fuse_chunk_rankings(rankings)

    if retriever == "hybrid":
        queries = retrieval_queries or (query,)

        # Each facet gets its own dense + BM25 fusion.
        rankings = [
            store.search_hybrid(
                facet_query,
                limit=candidate_limit,
                candidate_limit=candidate_limit,
            )
            for facet_query in queries
        ]

        # For multi-facet cases, fuse the hybrid rankings across facets.
        if len(rankings) == 1:
            return rankings[0]

        return fuse_chunk_rankings(rankings)

    raise ValueError(f"Unsupported retriever: {retriever}")


def unique_document_ids(results, *, limit: int) -> list[str]:
    document_ids = []
    seen = set()

    for result in results:
        document_id = result.payload.get("document_id")

        if not document_id or document_id in seen:
            continue

        seen.add(document_id)
        document_ids.append(document_id)

        if len(document_ids) == limit:
            break

    return document_ids


def retrieve_unique_documents(
    store: SemanticIndexStore,
    query: str,
    *,
    limit: int,
    retrieval_queries: tuple[str, ...] = (),
) -> list[str]:
    results = retrieve_candidate_results(
        store,
        query,
        limit=limit,
        retrieval_queries=retrieval_queries,
    )

    return unique_document_ids(results, limit=limit)


def normalize_evidence_text(value: str) -> str:
    return " ".join(value.casefold().split())


def evaluate_case(
    store: SemanticIndexStore,
    case: RetrievalCase,
    *,
    k: int,
    retriever: str = "dense",
) -> CaseResult:
    candidate_results = retrieve_candidate_results(
        store,
        case.query,
        limit=k,
        retrieval_queries=case.retrieval_queries,
        retriever=retriever,
    )

    retrieved = unique_document_ids(candidate_results, limit=k)

    reciprocal_rank = 0.0

    for rank, document_id in enumerate(retrieved, start=1):
        if document_id in case.relevant_document_ids:
            reciprocal_rank = 1.0 / rank
            break

    relevant_retrieved = set(retrieved) & case.relevant_document_ids
    recall_at_k = len(relevant_retrieved) / len(case.relevant_document_ids)

    # For multi-facet retrieval, search_multi returns the best evidence
    # chunk for each facet across the selected documents.
    #
    # For a single query, only the top K chunks count as returned
    # evidence. The wider candidate set is used only for document ranking.
    if case.retrieval_queries:
        evidence_results = candidate_results
    else:
        evidence_results = candidate_results[:k]

    retrieved_content = [
        normalize_evidence_text(str(result.payload.get("content", "")))
        for result in evidence_results
        if result.payload.get("document_id") in case.relevant_document_ids
    ]

    matched_evidence = []
    missing_evidence = []

    for expected in case.expected_evidence:
        normalized_expected = normalize_evidence_text(expected)

        if any(normalized_expected in content for content in retrieved_content):
            matched_evidence.append(expected)
        else:
            missing_evidence.append(expected)

    evidence_recall = (
        len(matched_evidence) / len(case.expected_evidence)
        if case.expected_evidence
        else None
    )

    return CaseResult(
        case_id=case.case_id,
        retrieved_document_ids=retrieved,
        relevant_document_ids=case.relevant_document_ids,
        reciprocal_rank=reciprocal_rank,
        recall_at_k=recall_at_k,
        evidence_recall=evidence_recall,
        matched_evidence=tuple(matched_evidence),
        missing_evidence=tuple(missing_evidence),
    )


def print_chunk_diagnostics(
    store: SemanticIndexStore,
    case: RetrievalCase,
    *,
    k: int,
    retriever="dense",
) -> None:
    """Print the retrieved chunks behind a benchmark case."""
    candidate_results = retrieve_candidate_results(
        store,
        case.query,
        limit=k,
        retrieval_queries=case.retrieval_queries,
        retriever=retriever,
    )

    print(f"--- CHUNK DIAGNOSTICS: {case.case_id} ---")
    print(
        f"Retrieval mode: {'multi-facet' if case.retrieval_queries else 'single-query'}"
    )

    if case.retrieval_queries:
        for index, query in enumerate(case.retrieval_queries, start=1):
            print(f"  Facet {index}: {query}")

    if not candidate_results:
        print("  No chunks retrieved.")
        return

    for rank, result in enumerate(candidate_results, start=1):
        payload = result.payload
        document_id = payload.get("document_id", "unknown")
        chunk_index = payload.get("chunk_index", "unknown")
        content = str(payload.get("content", "")).strip()

        # Single-query evidence recall counts only the top K chunks.
        # Multi-facet retrieval preserves the best chunk per document/facet.
        evidence_eligible = case.retrieval_queries or rank <= k

        print(
            f"\n  Rank {rank} | document={document_id} "
            f"| chunk={chunk_index} | score={result.score:.5f} "
            f"| evidence_eligible={bool(evidence_eligible)}"
        )
        print(f"  {content}")

    print()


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
    parser.add_argument(
        "--show-chunks",
        action="store_true",
        help="Print retrieved chunk content for selected benchmark cases.",
    )
    parser.add_argument(
        "--case-ids",
        nargs="+",
        default=[],
        help="Benchmark case IDs to diagnose, e.g. CORE-001 TX-001.",
    )
    parser.add_argument(
        "--retriever",
        choices=["dense", "bm25", "hybrid"],
        default="dense",
        help="Retrieval strategy: dense, BM25, or dense+BM25 hybrid.",
    )
    args = parser.parse_args()

    if args.k < 1:
        parser.error("--k must be positive")

    cases = load_benchmark(args.dataset)
    if args.case_ids and not args.show_chunks:
        parser.error("--case-ids requires --show-chunks")

    known_case_ids = {case.case_id for case in cases}
    unknown_case_ids = set(args.case_ids) - known_case_ids

    if unknown_case_ids:
        parser.error(f"Unknown case IDs: {sorted(unknown_case_ids)}")
    config = SemanticIndexConfig(storage_path=args.qdrant_path)

    results = []

    with SemanticIndexStore(config) as store:
        print("=== WEALTH PILOT RETRIEVAL EVALUATION ===")
        print(f"Benchmark cases : {len(cases)}")
        print(f"Qdrant points   : {store.count()}")
        print(f"Evaluation K    : {args.k}")
        print(f"Retriever       : {args.retriever}")
        print()

        for case in cases:
            result = evaluate_case(
                store,
                case,
                k=args.k,
                retriever=args.retriever,
            )
            results.append(result)

            hit = result.reciprocal_rank > 0
            print(f"{result.case_id}: {'HIT' if hit else 'MISS'}")
            print(f"  Query     : {case.query}")
            print(f"  Expected  : {sorted(result.relevant_document_ids)}")
            print(f"  Retrieved : {result.retrieved_document_ids}")
            print(f"  Recall@{args.k}: {result.recall_at_k:.3f}")
            print(f"  RR        : {result.reciprocal_rank:.3f}")
            if result.evidence_recall is not None:
                print(f"  Evidence Recall: " f"{result.evidence_recall:.3f}")
                print(f"  Evidence found : {list(result.matched_evidence)}")

                if result.missing_evidence:
                    print(f"  Evidence missed: " f"{list(result.missing_evidence)}")
            print()
            if args.show_chunks and (
                not args.case_ids or case.case_id in args.case_ids
            ):
                print_chunk_diagnostics(
                    store,
                    case,
                    k=args.k,
                    retriever=args.retriever,
                )

    total = len(results)

    hit_at_k = sum(result.reciprocal_rank > 0 for result in results) / total

    recall_at_k = sum(result.recall_at_k for result in results) / total

    mean_reciprocal_rank = sum(result.reciprocal_rank for result in results) / total

    print("=== AGGREGATE METRICS ===")
    print(f"Hit@{args.k} : {hit_at_k:.3f}")
    print(f"Recall@{args.k}: {recall_at_k:.3f}")
    print(f"MRR@{args.k}  : {mean_reciprocal_rank:.3f}")
    evidence_results = [
        result.evidence_recall
        for result in results
        if result.evidence_recall is not None
    ]

    print()

    if evidence_results:
        mean_evidence_recall = sum(evidence_results) / len(evidence_results)

        print("=== EVIDENCE METRICS ===")
        print(f"Evidence cases : {len(evidence_results)}")
        print(f"Evidence Recall: {mean_evidence_recall:.3f}")
    else:
        print("Evidence Recall: N/A (no evidence annotations)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
