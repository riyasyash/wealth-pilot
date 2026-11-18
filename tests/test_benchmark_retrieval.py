from types import SimpleNamespace

from app.services.semantic_index import SearchResult
import pytest

from scripts.benchmark_retrieval import latency_summary, percentile, run_benchmark
from scripts.evaluate_retrieval import RetrievalCase


def test_percentile_uses_nearest_rank():
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([1, 2, 3, 4, 5], 95) == 5


def test_percentile_is_independent_of_input_order():
    assert percentile([5, 1, 4, 2, 3], 50) == 3


def test_percentile_rejects_empty_samples():
    with pytest.raises(ValueError):
        percentile([], 50)


def test_percentile_rejects_invalid_percent():
    with pytest.raises(ValueError):
        percentile([1, 2, 3], 101)


def test_latency_summary_reports_expected_statistics():
    result = latency_summary([1, 2, 3, 4, 5])

    assert result == {
        "mean_ms": 3.0,
        "p50_ms": 3,
        "p95_ms": 5,
        "min_ms": 1,
        "max_ms": 5,
    }


class FakeBenchmarkStore:
    config = SimpleNamespace(
        embedding_model="test-model",
        embedding_dimension=384,
        collection_name="test-collection",
    )

    def __init__(self):
        self.calls = {"dense": 0, "bm25": 0, "hybrid": 0, "hybrid_rerank": 0}

    def count(self):
        return 10

    def _result(self):
        return [
            SearchResult(
                point_id="chunk-1",
                score=1.0,
                payload={
                    "document_id": "doc-a",
                    "content": "Minimum DSCR is 1.30x.",
                },
            )
        ]

    def search(self, query, *, limit):
        self.calls["dense"] += 1
        return self._result()

    def search_bm25(self, query, *, limit):
        self.calls["bm25"] += 1
        return self._result()

    def search_hybrid(self, query, *, limit, candidate_limit):
        self.calls["hybrid"] += 1
        return self._result()

    def search_hybrid_reranked(
        self,
        query,
        *,
        limit=5,
        candidate_limit=30,
        section=None,
        rrf_k=60,
    ):
        self.calls["hybrid_rerank"] += 1
        return self._result()


def test_run_benchmark_measures_all_strategies_and_cases():
    store = FakeBenchmarkStore()
    cases = [
        RetrievalCase(
            case_id="TEST-001",
            query="minimum DSCR",
            relevant_document_ids=frozenset({"doc-a"}),
            expected_evidence=("Minimum DSCR is 1.30x.",),
        )
    ]

    report = run_benchmark(
        store,
        cases,
        k=3,
        runs=3,
        warmup=1,
        seed=42,
        context_token_budget=1_200,
    )

    assert set(report["results"]) == {"dense", "bm25", "hybrid", "hybrid_rerank"}
    assert report["metadata"]["context_selection"]["token_budget"] == 1_200

    for strategy in ("dense", "bm25", "hybrid", "hybrid_rerank"):
        case_result = report["results"][strategy]["cases"]["TEST-001"]

        assert case_result["measured_runs"] == 3
        assert case_result["latency"]["mean_ms"] >= 0
        assert case_result["candidate_chunks"] == 1
        assert case_result["selected_context_chunks"] == 1
        assert case_result["selected_context_tokens"] <= 1_200
        assert case_result["selected_context_token_budget"] == 1_200

    assert all(count > 0 for count in store.calls.values())
