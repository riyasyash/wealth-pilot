from scripts.evaluate_retrieval import RetrievalCase, evaluate_case
from app.services.semantic_index import SearchResult


class FakeRetrievalStore:
    def __init__(self, *, single_results=None, multi_results=None):
        self.single_results = single_results or []
        self.multi_results = multi_results or []

    def search(self, query, *, limit=5, section=None):
        return self.single_results[:limit]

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

    result = evaluate_case(store, case, k=2)

    assert result.recall_at_k == 1.0
    assert result.evidence_recall == 2 / 3
    assert result.missing_evidence == ("30 November",)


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
