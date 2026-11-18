from scripts.evaluate_retrieval import (
    RetrievalCase,
    evaluate_case,
    fuse_document_facet_rankings,
    print_chunk_diagnostics,
    retrieve_candidate_results,
)
from app.services.semantic_index import SearchResult
from app.services.context_selector import count_tokens


class FakeRetrievalStore:
    def __init__(self, *, single_results=None, multi_results=None):
        self.single_results = single_results or []
        self.multi_results = multi_results or []

    def search(self, query, *, limit=5, section=None):
        results = self.single_results or self.multi_results
        return results[:limit]

    def search_bm25(self, query, *, limit=5, section=None):
        return self.search(query, limit=limit, section=section)

    def search_hybrid(
        self,
        query,
        *,
        limit=5,
        candidate_limit=None,
        section=None,
        rrf_k=60,
    ):
        return self.search(
            query,
            limit=candidate_limit or limit,
            section=section,
        )

    def search_multi(
        self,
        queries,
        *,
        limit=5,
        candidate_limit=30,
        section=None,
        rrf_k=60,
    ):
        return self.multi_results

    def search_hybrid_reranked(
        self,
        query,
        *,
        limit=5,
        candidate_limit=30,
        section=None,
        rrf_k=60,
    ):
        return self.search(
            query,
            limit=candidate_limit,
            section=section,
        )


def make_result(point_id, document_id, content):
    return SearchResult(
        point_id=point_id,
        score=0.9,
        payload={
            "document_id": document_id,
            "content": content,
        },
    )


def test_multi_facet_retrieval_measures_evidence_across_chunks():
    store = FakeRetrievalStore(
        multi_results=[
            make_result(
                "textile-dscr",
                "sector-textiles",
                "Mandatory minimum DSCR floor of 1.30x.",
            ),
            make_result(
                "textile-wc",
                "sector-textiles",
                "Typical working capital cycle is 90 days.",
            ),
        ]
    )

    case = RetrievalCase(
        case_id="TX-001",
        query="Textile DSCR and working capital cycle",
        relevant_document_ids=frozenset({"sector-textiles"}),
        retrieval_queries=(
            "minimum DSCR for textile sector",
            "working capital cycle for textile sector",
        ),
        expected_evidence=("1.30x", "90 days"),
    )

    result = evaluate_case(store, case, k=3)

    assert result.retrieved_document_ids == ["sector-textiles"]
    assert result.reciprocal_rank == 1.0
    assert result.recall_at_k == 1.0
    assert result.evidence_recall == 1.0
    assert result.matched_evidence == ("1.30x", "90 days")
    assert result.missing_evidence == ()


def test_evidence_recall_reports_missing_fact():
    store = FakeRetrievalStore(
        multi_results=[
            make_result(
                "textile-dscr",
                "sector-textiles",
                "Mandatory minimum DSCR floor of 1.30x.",
            ),
        ]
    )

    case = RetrievalCase(
        case_id="TX-001",
        query="Textile DSCR and working capital cycle",
        relevant_document_ids=frozenset({"sector-textiles"}),
        retrieval_queries=(
            "minimum DSCR for textile sector",
            "working capital cycle for textile sector",
        ),
        expected_evidence=("1.30x", "90 days"),
    )

    result = evaluate_case(store, case, k=3)

    assert result.evidence_recall == 0.5
    assert result.matched_evidence == ("1.30x",)
    assert result.missing_evidence == ("90 days",)


def test_single_query_evidence_uses_only_top_k_chunks():
    store = FakeRetrievalStore(
        single_results=[
            make_result(
                "chunk-1",
                "sector-textiles",
                "The DSCR floor is 1.30x.",
            ),
            make_result(
                "chunk-2",
                "sector-textiles",
                "The working capital cycle is 90 days.",
            ),
            make_result(
                "chunk-3",
                "sector-textiles",
                "The seasonal peak ends on 30 November.",
            ),
        ]
    )

    case = RetrievalCase(
        case_id="TX-001",
        query="Textile underwriting thresholds",
        relevant_document_ids=frozenset({"sector-textiles"}),
        expected_evidence=("1.30x", "90 days", "30 November"),
    )

    context_budget = sum(
        count_tokens(item.payload["content"]) for item in store.single_results[:2]
    )

    result = evaluate_case(
        store,
        case,
        k=2,
        context_token_budget=context_budget,
    )

    assert result.recall_at_k == 1.0

    # All three expected facts exist in the candidate pool.
    assert result.evidence_recall == 1.0
    assert result.matched_evidence == (
        "1.30x",
        "90 days",
        "30 November",
    )
    assert result.missing_evidence == ()

    # Only the first two chunks fit the single-query context budget.
    assert result.context_evidence_recall == 2 / 3
    assert result.matched_context_evidence == (
        "1.30x",
        "90 days",
    )
    assert result.missing_context_evidence == ("30 November",)


def test_evidence_recall_ignores_unrelated_documents():
    store = FakeRetrievalStore(
        multi_results=[
            make_result(
                "wrong-document",
                "sector-logistics",
                "The working capital cycle is 90 days.",
            ),
        ]
    )

    case = RetrievalCase(
        case_id="TX-001",
        query="Textile working capital cycle",
        relevant_document_ids=frozenset({"sector-textiles"}),
        retrieval_queries=("working capital cycle for textiles",),
        expected_evidence=("90 days",),
    )

    result = evaluate_case(store, case, k=3)

    assert result.recall_at_k == 0.0
    assert result.evidence_recall == 0.0
    assert result.missing_evidence == ("90 days",)


def test_unannotated_case_has_no_evidence_score():
    store = FakeRetrievalStore(
        single_results=[
            make_result(
                "chunk-1",
                "fair-lending",
                "Fair lending policy.",
            ),
        ]
    )

    case = RetrievalCase(
        case_id="FL-001",
        query="Fair lending policy",
        relevant_document_ids=frozenset({"fair-lending"}),
    )

    result = evaluate_case(store, case, k=3)

    assert result.evidence_recall is None
    assert result.matched_evidence == ()
    assert result.missing_evidence == ()


def test_chunk_diagnostics_print_single_query_candidates(capsys):
    store = FakeRetrievalStore(
        single_results=[
            make_result("chunk-1", "credit-policy-core", "DSCR floor is 1.25x."),
            make_result(
                "chunk-2", "credit-policy-core", "Operating history is 24 months."
            ),
            make_result("chunk-3", "other-policy", "Unrelated policy."),
        ]
    )
    case = RetrievalCase(
        case_id="CORE-001",
        query="minimum operating history and DSCR",
        relevant_document_ids=frozenset({"credit-policy-core"}),
    )

    print_chunk_diagnostics(store, case, k=1)
    output = capsys.readouterr().out

    assert "CHUNK DIAGNOSTICS: CORE-001" in output
    assert "chunk=unknown" in output
    assert "DSCR floor is 1.25x." in output
    assert "selected=True" in output
    assert "Operating history is 24 months." in output
    assert "selected=False" in output


def test_chunk_diagnostics_prints_all_multi_facet_chunks(capsys):
    store = FakeRetrievalStore(
        multi_results=[
            make_result("chunk-1", "credit-policy-core", "DSCR floor is 1.25x."),
            make_result(
                "chunk-2", "credit-policy-core", "Operating history is 24 months."
            ),
        ]
    )
    case = RetrievalCase(
        case_id="CORE-001",
        query="minimum operating history and DSCR",
        relevant_document_ids=frozenset({"credit-policy-core"}),
        retrieval_queries=(
            "minimum operating history",
            "minimum DSCR",
        ),
    )

    print_chunk_diagnostics(store, case, k=1)
    output = capsys.readouterr().out

    assert "Facet 1: minimum operating history" in output
    assert "Facet 2: minimum DSCR" in output
    assert "Operating history is 24 months." in output
    assert "selected=True" in output


def result(point_id, document_id, content):
    return SearchResult(
        point_id=point_id,
        score=1.0,
        payload={
            "document_id": document_id,
            "content": content,
        },
    )


def test_multi_facet_fusion_ranks_documents_and_preserves_facet_chunks():
    rankings = [
        [
            result("a-f1", "doc-a", "DSCR must be 1.30x."),
            result("a-f1-duplicate", "doc-a", "Duplicate DSCR chunk."),
            result("b-f1", "doc-b", "Working capital cycle is 90 days."),
        ],
        [
            result("a-f2", "doc-a", "Working capital cycle is 90 days."),
            result("b-f2", "doc-b", "DSCR must be 1.30x."),
        ],
    ]

    results = fuse_document_facet_rankings(rankings, limit=2)

    # Document A ranks first in both facets and must rank first overall.
    assert results[0].payload["document_id"] == "doc-a"

    # The best chunk for each facet is preserved.
    doc_a_chunks = [
        item.point_id for item in results if item.payload["document_id"] == "doc-a"
    ]
    assert doc_a_chunks == ["a-f1", "a-f2"]

    # Duplicate chunks from the same document/facet are discarded.
    assert "a-f1-duplicate" not in {item.point_id for item in results}


class FakeStore:
    def __init__(self):
        self.rankings = {
            "DSCR": [
                result("a-dscr", "doc-a", "Minimum DSCR is 1.30x."),
                result("b-dscr", "doc-b", "Minimum DSCR is 1.50x."),
            ],
            "working capital": [
                result("a-wc", "doc-a", "Working capital cycle is 90 days."),
                result("b-wc", "doc-b", "Working capital cycle is 60 days."),
            ],
        }

    def search(self, query, *, limit):
        return self.rankings[query][:limit]

    def search_bm25(self, query, *, limit):
        return self.rankings[query][:limit]

    def search_hybrid(self, query, *, limit, candidate_limit):
        return self.rankings[query][:limit]

    def search_multi(
        self,
        queries,
        *,
        limit=5,
        candidate_limit=30,
        section=None,
        rrf_k=60,
    ):
        rankings = [self.search(query, limit=candidate_limit) for query in queries]

        return fuse_document_facet_rankings(
            rankings,
            limit=limit,
            rrf_k=rrf_k,
        )

    def search_hybrid_reranked(
        self,
        query,
        *,
        limit=5,
        candidate_limit=30,
        section=None,
        rrf_k=60,
    ):
        return self.search(query, limit=candidate_limit)


def test_all_retrievers_use_same_multi_facet_fusion_contract():
    store = FakeStore()
    queries = ("DSCR", "working capital")

    results_by_strategy = {
        strategy: retrieve_candidate_results(
            store,
            "combined query",
            limit=1,
            retrieval_queries=queries,
            retriever=strategy,
        )
        for strategy in ("dense", "bm25", "hybrid", "hybrid_rerank")
    }

    for results in results_by_strategy.values():
        candidate_document_ids = list(
            dict.fromkeys(item.payload["document_id"] for item in results)
        )

        # Candidate pool can contain both documents.
        assert candidate_document_ids == ["doc-a", "doc-b"]

        # The actual context budget selects only the top document.
        context_results = [
            item for item in results if item.payload["document_id"] == "doc-a"
        ]

        assert {item.point_id for item in context_results} == {"a-dscr", "a-wc"}


def test_evidence_recall_distinguishes_candidate_pool_from_context_budget():
    store = FakeStore()

    case = RetrievalCase(
        case_id="TEST-001",
        query="DSCR and working capital requirements",
        relevant_document_ids=frozenset({"doc-a", "doc-b"}),
        retrieval_queries=("DSCR", "working capital"),
        expected_evidence=(
            "Minimum DSCR is 1.30x.",
            "Working capital cycle is 90 days.",
            "Minimum DSCR is 1.50x.",
            "Working capital cycle is 60 days.",
        ),
    )

    result = evaluate_case(
        store,
        case,
        k=1,
        retriever="dense",
    )

    assert result.retrieved_document_ids == ["doc-a"]

    # Both documents are in the candidate pool, so all four facts are found.
    assert result.evidence_recall == 1.0

    # Only doc-a is selected for context, so only its two facts count.
    assert result.context_evidence_recall == 0.5
    assert result.matched_context_evidence == (
        "Minimum DSCR is 1.30x.",
        "Working capital cycle is 90 days.",
    )


def test_hybrid_rerank_strategy_is_supported():
    expected = [
        make_result(
            "reranked-1",
            "sector-textiles",
            "Minimum DSCR is 1.30x.",
        )
    ]
    store = FakeRetrievalStore(single_results=expected)

    results = retrieve_candidate_results(
        store,
        "minimum textile DSCR",
        limit=3,
        retriever="hybrid_rerank",
    )

    assert results == expected
