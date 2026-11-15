from __future__ import annotations

import argparse
import json
import math
import platform
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from app.services.semantic_index import SemanticIndexConfig, SemanticIndexStore
from scripts.evaluate_retrieval import (
    evaluate_case,
    load_benchmark,
    retrieve_candidate_results,
    unique_document_ids,
)
from app.services.context_selector import (
    DEFAULT_CONTEXT_TOKEN_BUDGET,
    TOKENIZER_ENCODING,
    select_context,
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
STRATEGIES = ("dense", "bm25", "hybrid")


def percentile(values: list[float], percent: float) -> float:
    """Return a nearest-rank percentile in milliseconds."""
    if not values:
        raise ValueError("Cannot calculate a percentile without samples")

    if not 0 <= percent <= 100:
        raise ValueError("percent must be between 0 and 100")

    ordered = sorted(values)
    rank = max(1, math.ceil((percent / 100) * len(ordered)))
    return ordered[rank - 1]


def latency_summary(samples: list[float]) -> dict[str, float]:
    if not samples:
        raise ValueError("Cannot summarize an empty sample")

    return {
        "mean_ms": sum(samples) / len(samples),
        "p50_ms": percentile(samples, 50),
        "p95_ms": percentile(samples, 95),
        "min_ms": min(samples),
        "max_ms": max(samples),
    }


def selected_context_count(candidate_results, case, k: int) -> int:
    if case.retrieval_queries:
        selected_document_ids = set(unique_document_ids(candidate_results, limit=k))
        return sum(
            result.payload.get("document_id") in selected_document_ids
            for result in candidate_results
        )

    return min(len(candidate_results), k)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark Wealth Pilot retrieval latency and quality."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--qdrant-path",
        type=Path,
        default=Path("data/wealthpilot/runtime/qdrant"),
    )
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument(
        "--runs",
        type=int,
        default=10,
        help="Measured runs per case and strategy (default: 10).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=2,
        help="Unmeasured warmup runs per case and strategy (default: 2).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path for the full JSON benchmark report.",
    )
    parser.add_argument(
        "--context-token-budget",
        type=int,
        default=DEFAULT_CONTEXT_TOKEN_BUDGET,
        help="Maximum retrieved chunk-content tokens passed to the generator.",
    )
    return parser


def run_benchmark(
    store: SemanticIndexStore,
    cases,
    *,
    k: int,
    runs: int,
    warmup: int,
    seed: int,
    context_token_budget: int = DEFAULT_CONTEXT_TOKEN_BUDGET,
) -> dict:
    if context_token_budget < 1:
        raise ValueError("context_token_budget must be positive")
    rng = random.Random(seed)
    jobs = [(strategy, case) for strategy in STRATEGIES for case in cases]

    # Warm up every strategy/case combination. This also initializes
    # the lazy BM25 index before any measured BM25 or hybrid invocation.
    for _ in range(warmup):
        warmup_jobs = jobs.copy()
        rng.shuffle(warmup_jobs)

        for strategy, case in warmup_jobs:
            retrieve_candidate_results(
                store,
                case.query,
                limit=k,
                retrieval_queries=case.retrieval_queries,
                retriever=strategy,
            )

    timings: dict[tuple[str, str], list[float]] = defaultdict(list)

    # Each round measures every strategy/case combination once.
    # Shuffling reduces systematic ordering bias between strategies.
    for _ in range(runs):
        measured_jobs = jobs.copy()
        rng.shuffle(measured_jobs)

        for strategy, case in measured_jobs:
            started = time.perf_counter_ns()

            retrieve_candidate_results(
                store,
                case.query,
                limit=k,
                retrieval_queries=case.retrieval_queries,
                retriever=strategy,
            )

            elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
            timings[(strategy, case.case_id)].append(elapsed_ms)

    strategy_reports = {}

    for strategy in STRATEGIES:
        case_reports = {}
        strategy_samples = []
        hit_values = []
        recall_values = []
        reciprocal_rank_values = []
        pool_evidence_values = []
        context_evidence_values = []

        for case in cases:
            samples = timings[(strategy, case.case_id)]
            strategy_samples.extend(samples)

            # Quality evaluation is deliberately outside the timed section.
            quality = evaluate_case(
                store,
                case,
                k=k,
                retriever=strategy,
                context_token_budget=context_token_budget,
            )

            # Candidate/context counts are descriptive, not timed.
            candidates = retrieve_candidate_results(
                store,
                case.query,
                limit=k,
                retrieval_queries=case.retrieval_queries,
                retriever=strategy,
            )
            context_selection = select_context(
                candidates,
                token_budget=context_token_budget,
            )

            case_reports[case.case_id] = {
                "retrieval_mode": (
                    "multi_facet" if case.retrieval_queries else "single_query"
                ),
                "measured_runs": len(samples),
                "latency": latency_summary(samples),
                "candidate_chunks": len(candidates),
                "selected_context_chunks": context_selection.chunk_count,
                "selected_context_tokens": context_selection.token_count,
                "selected_context_token_budget": context_selection.token_budget,
                "skipped_chunks_for_budget": context_selection.skipped_for_budget,
                "hit": quality.reciprocal_rank > 0,
                "recall_at_k": quality.recall_at_k,
                "reciprocal_rank": quality.reciprocal_rank,
                "candidate_pool_evidence_recall": quality.evidence_recall,
                "selected_context_evidence_recall": (quality.context_evidence_recall),
            }

            hit_values.append(float(quality.reciprocal_rank > 0))
            recall_values.append(quality.recall_at_k)
            reciprocal_rank_values.append(quality.reciprocal_rank)

            if quality.evidence_recall is not None:
                pool_evidence_values.append(quality.evidence_recall)

            if quality.context_evidence_recall is not None:
                context_evidence_values.append(quality.context_evidence_recall)

        strategy_reports[strategy] = {
            "latency": latency_summary(strategy_samples),
            "quality": {
                "hit_at_k": sum(hit_values) / len(hit_values),
                "recall_at_k": sum(recall_values) / len(recall_values),
                "mrr_at_k": (sum(reciprocal_rank_values) / len(reciprocal_rank_values)),
                "candidate_pool_evidence_recall": (
                    sum(pool_evidence_values) / len(pool_evidence_values)
                    if pool_evidence_values
                    else None
                ),
                "selected_context_evidence_recall": (
                    sum(context_evidence_values) / len(context_evidence_values)
                    if context_evidence_values
                    else None
                ),
            },
            "cases": case_reports,
        }

    return {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "embedding_model": store.config.embedding_model,
            "embedding_dimension": store.config.embedding_dimension,
            "collection_name": store.config.collection_name,
            "qdrant_points": store.count(),
            "dataset_cases": len(cases),
            "k": k,
            "measured_runs_per_case": runs,
            "warmup_runs_per_case": warmup,
            "random_seed": seed,
            "strategies": list(STRATEGIES),
            "timing_boundary": (
                "Includes query embedding, retrieval, and fusion. "
                "Excludes store/model startup, BM25 index construction, "
                "quality evaluation, and console/file output."
            ),
            "percentile_method": "nearest_rank",
            "cost_note": (
                "No monetary cost is estimated. The configured embedding "
                "provider is local FastEmbed; this benchmark reports latency, "
                "not CPU energy or infrastructure cost."
            ),
            "context_selection": {
                "token_budget": context_token_budget,
                "tokenizer": TOKENIZER_ENCODING,
                "counted_content": "retrieved chunk content only",
                "selection_policy": (
                    "rank-preserving first-fit; deduplicate by point ID and content; "
                    "select complete chunks only"
                ),
            },
        },
        "results": strategy_reports,
    }


def print_report(report: dict) -> None:
    metadata = report["metadata"]

    print("=== WEALTH PILOT RETRIEVAL BENCHMARK ===")
    print(f"Cases       : {metadata['dataset_cases']}")
    print(f"Qdrant points: {metadata['qdrant_points']}")
    print(f"K           : {metadata['k']}")
    print(f"Measured runs: {metadata['measured_runs_per_case']}")
    print(f"Warmup runs : {metadata['warmup_runs_per_case']}")
    print(f"Context budget: {metadata['context_selection']['token_budget']} tokens")
    print()

    print(
        f"{'Strategy':<10} {'Mean ms':>10} {'P50 ms':>10} "
        f"{'P95 ms':>10} {'MRR@K':>10} {'Evidence':>12}"
    )
    print("-" * 68)

    for strategy, result in report["results"].items():
        latency = result["latency"]
        quality = result["quality"]
        evidence = quality["selected_context_evidence_recall"]

        evidence_display = f"{evidence:.3f}" if evidence is not None else "N/A"

        print(
            f"{strategy:<10} "
            f"{latency['mean_ms']:>10.2f} "
            f"{latency['p50_ms']:>10.2f} "
            f"{latency['p95_ms']:>10.2f} "
            f"{quality['mrr_at_k']:>10.3f} "
            f"{evidence_display:>12}"
        )

    print()
    print("=== PER-CASE LATENCY (P50 / P95 ms) ===")

    for strategy, result in report["results"].items():
        print(f"\n{strategy.upper()}")

        for case_id, case_result in result["cases"].items():
            latency = case_result["latency"]
            print(
                f"  {case_id:<10} "
                f"P50={latency['p50_ms']:.2f} "
                f"P95={latency['p95_ms']:.2f} "
                f"chunks={case_result['candidate_chunks']} "
                f"context={case_result['selected_context_chunks']} "
                f"tokens={case_result['selected_context_tokens']}"
            )


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.k < 1:
        parser.error("--k must be positive")

    if args.runs < 1:
        parser.error("--runs must be positive")

    if args.warmup < 1:
        parser.error("--warmup must be positive")
    if args.context_token_budget < 1:
        parser.error("--context-token-budget must be positive")

    cases = load_benchmark(args.dataset)
    config = SemanticIndexConfig(storage_path=args.qdrant_path)

    with SemanticIndexStore(config) as store:
        report = run_benchmark(
            store,
            cases,
            k=args.k,
            runs=args.runs,
            warmup=args.warmup,
            seed=args.seed,
            context_token_budget=args.context_token_budget,
        )

    print_report(report)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )
        print(f"\nJSON report written to: {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
