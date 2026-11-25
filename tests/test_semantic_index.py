from __future__ import annotations
from qdrant_client import QdrantClient, models

import re

import pytest

from app.services.corpus_loader import load_corpus_documents
from app.services.document_chunker import chunk_markdown
from app.services.semantic_index import (
    CorpusDocument,
    SemanticIndexConfig,
    SemanticIndexStore,
    SearchResult,
)


class FakeEmbedder:
    """
    Deterministic test embedder.

    This verifies Qdrant persistence, filtering and retrieval mechanics
    without downloading or calling a real embedding model.
    """

    DIMENSION = 6

    KEYWORDS = {
        "textile": 0,
        "textiles": 0,
        "fabric": 0,
        "garment": 0,
        "seasonal": 1,
        "seasonality": 1,
        "demand": 1,
        "cash": 2,
        "cashflow": 2,
        "liquidity": 2,
        "credit": 3,
        "policy": 3,
        "underwriting": 3,
        "fair": 4,
        "lending": 4,
        "discrimination": 4,
        "document": 5,
        "verification": 5,
    }

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.DIMENSION

        for token in re.findall(r"[a-z]+", text.lower()):
            index = self.KEYWORDS.get(token)
            if index is not None:
                vector[index] += 1.0

        magnitude = sum(value * value for value in vector) ** 0.5

        if magnitude:
            vector = [value / magnitude for value in vector]

        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def make_document(
    document_id: str,
    content: str,
    *,
    section: str = "policy",
) -> CorpusDocument:
    return CorpusDocument(
        document_id=document_id,
        title=f"Document {document_id}",
        section=section,
        source_path=f"corpus/{document_id}.md",
        content=content,
    )


def make_config(tmp_path, **overrides) -> SemanticIndexConfig:
    values = {
        "storage_path": tmp_path / "qdrant",
        "embedding_dimension": FakeEmbedder.DIMENSION,
        "chunk_size_chars": 100,
        "overlap_chars": 15,
    }
    values.update(overrides)
    return SemanticIndexConfig(**values)


def test_chunk_markdown_preserves_source_content():
    content = (
        "# Credit policy\n\n"
        "Textiles have seasonal demand and working capital requirements.\n\n"
        "Cash flow and liquidity must be assessed using verified records.\n\n"
        "Credit policy requirements apply to every underwriting assessment."
    )

    chunks = chunk_markdown(
        content,
        chunk_size_chars=100,
        overlap_chars=15,
    )

    assert len(chunks) > 1
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))

    for chunk in chunks:
        assert chunk.content.strip()
        assert len(chunk.content) <= 100

    # Every source paragraph must remain represented in the chunks.
    combined = "\n".join(chunk.content for chunk in chunks)

    assert "# Credit policy" in combined
    assert "Textiles have seasonal demand" in combined
    assert "Cash flow and liquidity" in combined
    assert "Credit policy requirements" in combined


def test_chunk_markdown_handles_empty_content():
    assert chunk_markdown(" \n\n ") == []


def test_chunk_markdown_rejects_invalid_overlap():
    with pytest.raises(ValueError, match="overlap_chars"):
        chunk_markdown(
            "Some content",
            chunk_size_chars=100,
            overlap_chars=100,
        )


def test_repository_corpus_manifest_loads_all_documents():
    documents = load_corpus_documents()

    assert len(documents) == 13
    assert len({document.document_id for document in documents}) == 13

    assert any(
        document.document_id == "fair-lending" and document.section == "compliance"
        for document in documents
    )

    assert any(
        document.document_id == "sector-textiles"
        and document.section == "sector_policy"
        for document in documents
    )


def test_index_and_retrieve_relevant_document(tmp_path):
    config = make_config(tmp_path)

    with SemanticIndexStore(config, embedder=FakeEmbedder()) as store:
        store.index_document(
            make_document(
                "sector-textiles",
                (
                    "Textiles fabric and garment businesses experience "
                    "seasonal demand. Assess cash flow and liquidity."
                ),
                section="sector_policy",
            )
        )

        results = store.search("fabric seasonal demand", limit=3)

    assert results
    assert results[0].payload["document_id"] == "sector-textiles"
    assert results[0].payload["section"] == "sector_policy"
    assert results[0].payload["content"]
    assert results[0].score > 0


def test_search_supports_section_filter(tmp_path):
    config = make_config(tmp_path)

    with SemanticIndexStore(config, embedder=FakeEmbedder()) as store:
        store.index_document(
            make_document(
                "textile-policy",
                "Textiles fabric seasonal demand and cash flow.",
                section="sector_policy",
            )
        )
        store.index_document(
            make_document(
                "fair-lending",
                "Fair lending and discrimination requirements.",
                section="compliance",
            )
        )

        results = store.search(
            "fair lending",
            section="sector_policy",
        )

    assert all(result.payload["section"] == "sector_policy" for result in results)


def test_index_survives_store_recreation(tmp_path):
    config = make_config(tmp_path)

    with SemanticIndexStore(config, embedder=FakeEmbedder()) as store:
        store.index_document(
            make_document(
                "credit-policy",
                "Credit policy and underwriting requirements.",
            )
        )
        assert store.count() == 1

    # A new client instance opens the same persistent Qdrant directory.
    with SemanticIndexStore(config, embedder=FakeEmbedder()) as store:
        results = store.search("credit policy")

        assert store.count() == 1
        assert results[0].payload["document_id"] == "credit-policy"


def test_reindexing_is_idempotent(tmp_path):
    config = make_config(tmp_path)
    document = make_document(
        "credit-policy",
        "Credit policy and underwriting requirements.",
    )

    with SemanticIndexStore(config, embedder=FakeEmbedder()) as store:
        first_count = store.index_document(document)
        second_count = store.index_document(document)

        assert first_count == second_count
        assert store.count() == first_count


def test_reindexing_removes_obsolete_chunks(tmp_path):
    config = make_config(
        tmp_path,
        chunk_size_chars=60,
        overlap_chars=5,
    )

    long_document = make_document(
        "credit-policy",
        (
            "Credit policy requires verified evidence and underwriting review.\n\n"
            "Textiles have seasonal demand and cash flow requirements.\n\n"
            "Liquidity and repayment capacity must be assessed."
        ),
    )

    short_document = make_document(
        "credit-policy",
        "Credit policy requires verified evidence.",
    )

    with SemanticIndexStore(config, embedder=FakeEmbedder()) as store:
        original_count = store.index_document(long_document)
        replacement_count = store.index_document(short_document)

        assert original_count > replacement_count
        assert store.count() == replacement_count


def test_delete_document_removes_its_chunks(tmp_path):
    config = make_config(tmp_path)

    with SemanticIndexStore(config, embedder=FakeEmbedder()) as store:
        store.index_document(
            make_document(
                "credit-policy",
                "Credit policy and underwriting requirements.",
            )
        )

        store.delete_document("credit-policy")

        assert store.count() == 0
        assert store.search("credit policy") == []


def test_search_rejects_empty_query(tmp_path):
    config = make_config(tmp_path)

    with SemanticIndexStore(config, embedder=FakeEmbedder()) as store:
        with pytest.raises(ValueError, match="query"):
            store.search("  ")


def test_search_rejects_invalid_limit(tmp_path):
    config = make_config(tmp_path)

    with SemanticIndexStore(config, embedder=FakeEmbedder()) as store:
        with pytest.raises(ValueError, match="limit"):
            store.search("credit policy", limit=0)


def create_collection_with_schema(config, *, dimension, distance):
    client = QdrantClient(path=str(config.storage_path))
    client.create_collection(
        collection_name=config.collection_name,
        vectors_config=models.VectorParams(
            size=dimension,
            distance=distance,
        ),
    )
    client.close()


def test_existing_collection_rejects_embedding_dimension_mismatch(tmp_path):
    config = make_config(tmp_path)

    create_collection_with_schema(
        config,
        dimension=FakeEmbedder.DIMENSION + 1,
        distance=models.Distance.COSINE,
    )

    with pytest.raises(ValueError, match="embedding dimension"):
        SemanticIndexStore(config, embedder=FakeEmbedder())


def test_existing_collection_rejects_distance_metric_mismatch(tmp_path):
    config = make_config(tmp_path)

    create_collection_with_schema(
        config,
        dimension=FakeEmbedder.DIMENSION,
        distance=models.Distance.DOT,
    )

    with pytest.raises(ValueError, match="distance"):
        SemanticIndexStore(config, embedder=FakeEmbedder())


def test_search_multi_fuses_documents_and_preserves_facet_chunks(
    tmp_path,
    monkeypatch,
):
    config = make_config(tmp_path)

    with SemanticIndexStore(config, embedder=FakeEmbedder()) as store:
        facet_results = {
            "minimum DSCR": [
                SearchResult(
                    "auto-1",
                    0.90,
                    {"document_id": "sector-auto"},
                ),
                SearchResult(
                    "auto-2",
                    0.89,
                    {"document_id": "sector-auto"},
                ),
                SearchResult(
                    "textile-dscr",
                    0.85,
                    {"document_id": "sector-textiles"},
                ),
            ],
            "working capital cycle": [
                SearchResult(
                    "textile-wc",
                    0.91,
                    {"document_id": "sector-textiles"},
                ),
                SearchResult(
                    "logistics-1",
                    0.87,
                    {"document_id": "sector-logistics"},
                ),
                SearchResult(
                    "textile-wc-duplicate",
                    0.86,
                    {"document_id": "sector-textiles"},
                ),
            ],
        }

        def fake_search(query, *, limit=5, section=None):
            return facet_results[query][:limit]

        monkeypatch.setattr(store, "search", fake_search)

        results = store.search_multi(
            ["minimum DSCR", "working capital cycle"],
            limit=3,
            candidate_limit=10,
        )

    # Both facet chunks should be retained for the top-ranked document.
    textile_results = [
        result
        for result in results
        if result.payload["document_id"] == "sector-textiles"
    ]

    assert [result.point_id for result in textile_results] == [
        "textile-dscr",
        "textile-wc",
    ]

    # The same document must not be counted multiple times per facet.
    assert "textile-wc-duplicate" not in {result.point_id for result in results}

    # Document ranking is based on RRF, not raw chunk similarity.
    document_order = list(
        dict.fromkeys(result.payload["document_id"] for result in results)
    )

    assert document_order[0] == "sector-textiles"


def test_search_multi_rejects_invalid_queries_and_limits(tmp_path):
    config = make_config(tmp_path)

    with SemanticIndexStore(config, embedder=FakeEmbedder()) as store:
        with pytest.raises(ValueError, match="queries"):
            store.search_multi([" ", ""])

        with pytest.raises(ValueError, match="limit"):
            store.search_multi(["credit policy"], limit=0)

        with pytest.raises(ValueError, match="candidate_limit"):
            store.search_multi(
                ["credit policy"],
                candidate_limit=0,
            )

        with pytest.raises(ValueError, match="rrf_k"):
            store.search_multi(
                ["credit policy"],
                rrf_k=0,
            )


def test_markdown_and_pdf_sources_coexist(tmp_path):
    from app.services.document_loaders.base import DocumentPage

    config = make_config(tmp_path)

    markdown = CorpusDocument(
        document_id="credit-policy",
        title="Credit Policy",
        section="policy",
        source_path="corpus/credit-policy.md",
        content="# Eligibility\n\nCredit policy requirements.",
        source_format="markdown",
    )

    pdf = CorpusDocument(
        document_id="credit-policy",
        title="Credit Policy",
        section="policy",
        source_path="corpus/credit-policy.pdf",
        content="Credit policy requirements from PDF.",
        source_format="pdf",
        pages=(
            DocumentPage(
                page_number=3,
                content="Credit policy requirements from PDF.",
            ),
        ),
    )

    with SemanticIndexStore(config, embedder=FakeEmbedder()) as store:
        store.index_document(markdown)
        store.index_document(pdf)

        assert store.count() == 2

        results = store.search("credit policy", limit=10)
        formats = {result.payload["source_format"] for result in results}

        assert formats == {"markdown", "pdf"}


def test_reindexing_one_format_preserves_other_format(tmp_path):
    from app.services.document_loaders.base import DocumentPage

    config = make_config(tmp_path)

    markdown = make_document(
        "credit-policy",
        "Credit policy and underwriting requirements.",
    )

    pdf = CorpusDocument(
        document_id="credit-policy",
        title="Document credit-policy",
        section="policy",
        source_path="corpus/credit-policy.pdf",
        content="Credit policy requirements from PDF.",
        source_format="pdf",
        pages=(
            DocumentPage(
                page_number=2,
                content="Credit policy requirements from PDF.",
            ),
        ),
    )

    updated_markdown = make_document(
        "credit-policy",
        "Credit policy requirements updated.",
    )

    with SemanticIndexStore(config, embedder=FakeEmbedder()) as store:
        store.index_document(markdown)
        store.index_document(pdf)
        store.index_document(updated_markdown)

        assert store.count() == 2

        results = store.search("credit policy", limit=10)
        formats = {result.payload["source_format"] for result in results}

        assert formats == {"markdown", "pdf"}


def test_pdf_chunks_preserve_page_numbers(tmp_path):
    from app.services.document_loaders.base import DocumentPage

    config = make_config(tmp_path)

    document = CorpusDocument(
        document_id="credit-policy",
        title="Credit Policy",
        section="policy",
        source_path="corpus/credit-policy.pdf",
        content="",
        source_format="pdf",
        pages=(
            DocumentPage(1, "Credit policy requirements."),
            DocumentPage(4, "Underwriting and liquidity requirements."),
        ),
    )

    with SemanticIndexStore(config, embedder=FakeEmbedder()) as store:
        store.index_document(document)

        results = store.search("credit policy", limit=10)

        page_numbers = {result.payload["page_number"] for result in results}

        assert page_numbers == {1, 4}


def test_bm25_retrieves_exact_financial_identifiers(tmp_path):
    config = make_config(tmp_path)

    with SemanticIndexStore(config, embedder=FakeEmbedder()) as store:
        store.index_document(
            make_document(
                "sector-textiles",
                "Textile borrowers require a minimum DSCR of 1.30x "
                "and a working capital cycle of 90 days.",
            )
        )
        store.index_document(
            make_document(
                "fair-lending",
                "Fair lending policies prohibit discriminatory " "credit decisions.",
            )
        )

        results = store.search_bm25("DSCR 1.30x", limit=5)

    assert results
    assert results[0].payload["document_id"] == "sector-textiles"


def test_bm25_respects_section_filter(tmp_path):
    config = make_config(tmp_path)

    with SemanticIndexStore(config, embedder=FakeEmbedder()) as store:
        store.index_document(
            make_document(
                "sector-textiles",
                "Textile borrowers require a minimum DSCR of 1.30x.",
                section="sector_policy",
            )
        )
        store.index_document(
            make_document(
                "risk-grading",
                "The minimum DSCR threshold is 1.50x.",
                section="risk_policy",
            )
        )

        results = store.search_bm25(
            "minimum DSCR",
            section="sector_policy",
        )

    assert results
    assert all(result.payload["section"] == "sector_policy" for result in results)


def test_bm25_index_invalidates_after_reindexing(tmp_path):
    config = make_config(tmp_path)

    with SemanticIndexStore(config, embedder=FakeEmbedder()) as store:
        store.index_document(
            make_document(
                "credit-policy",
                "Credit applications require verified records.",
            )
        )

        assert store.search_bm25("liquidity covenant") == []

        store.index_document(
            make_document(
                "credit-policy",
                "Credit applications require a liquidity covenant.",
            )
        )

        results = store.search_bm25("liquidity covenant")

    assert results
    assert results[0].payload["document_id"] == "credit-policy"


def test_bm25_rejects_invalid_inputs(tmp_path):
    config = make_config(tmp_path)

    with SemanticIndexStore(config, embedder=FakeEmbedder()) as store:
        with pytest.raises(ValueError, match="query"):
            store.search_bm25(" ")

        with pytest.raises(ValueError, match="limit"):
            store.search_bm25("credit policy", limit=0)


def test_search_hybrid_fuses_dense_and_bm25_with_logical_deduplication(
    tmp_path,
    monkeypatch,
):
    config = make_config(tmp_path)

    with SemanticIndexStore(config, embedder=FakeEmbedder()) as store:
        dense_results = [
            SearchResult(
                point_id="markdown-chunk-1",
                score=0.95,
                payload={
                    "document_id": "credit-policy",
                    "content_hash": "same-content",
                    "content": "Mandatory human review above threshold.",
                    "source_format": "markdown",
                    "source_path": "credit-policy.md",
                },
            ),
            SearchResult(
                point_id="dense-chunk-2",
                score=0.90,
                payload={
                    "document_id": "risk-grading",
                    "content_hash": "risk-content",
                    "content": "Risk grade thresholds.",
                    "source_format": "markdown",
                    "source_path": "risk-grading.md",
                },
            ),
        ]

        bm25_results = [
            SearchResult(
                point_id="pdf-chunk-1",
                score=12.0,
                payload={
                    "document_id": "credit-policy",
                    "content_hash": "same-content",
                    "content": "Mandatory human review above threshold.",
                    "source_format": "pdf",
                    "source_path": "credit-policy.pdf",
                    "page_number": 4,
                },
            ),
            SearchResult(
                point_id="bm25-chunk-3",
                score=8.0,
                payload={
                    "document_id": "adverse-action",
                    "content_hash": "adverse-content",
                    "content": "Exactly one primary reason code.",
                    "source_format": "pdf",
                    "source_path": "adverse-action.pdf",
                    "page_number": 2,
                },
            ),
        ]

        monkeypatch.setattr(
            store,
            "search",
            lambda query, **kwargs: dense_results,
        )
        monkeypatch.setattr(
            store,
            "search_bm25",
            lambda query, **kwargs: bm25_results,
        )

        results = store.search_hybrid(
            "mandatory human review",
            limit=5,
            candidate_limit=10,
            rrf_k=60,
        )

    # The duplicate Markdown/PDF chunk must appear only once.
    logical_keys = [SemanticIndexStore._logical_chunk_key(result) for result in results]
    assert len(logical_keys) == len(set(logical_keys))

    # A chunk found by both retrievers receives both RRF contributions.
    merged = next(
        result for result in results if result.payload["document_id"] == "credit-policy"
    )
    assert merged.score == pytest.approx((1 / 61) + (1 / 61))

    # The selected result retains its original source metadata.
    assert merged.payload["source_format"] == "markdown"
    assert merged.payload["source_path"] == "credit-policy.md"


def test_search_hybrid_can_return_bm25_only_results(tmp_path, monkeypatch):
    config = make_config(tmp_path)

    with SemanticIndexStore(config, embedder=FakeEmbedder()) as store:
        bm25_result = SearchResult(
            point_id="bm25-only",
            score=5.0,
            payload={
                "document_id": "sector-textiles",
                "content_hash": "textile-content",
                "content": "DSCR is 1.30x.",
            },
        )

        monkeypatch.setattr(
            store,
            "search",
            lambda query, **kwargs: [],
        )
        monkeypatch.setattr(
            store,
            "search_bm25",
            lambda query, **kwargs: [bm25_result],
        )

        results = store.search_hybrid("DSCR 1.30x")

    assert len(results) == 1
    assert results[0].point_id == "bm25-only"


def test_search_hybrid_rejects_invalid_inputs(tmp_path):
    config = make_config(tmp_path)

    with SemanticIndexStore(config, embedder=FakeEmbedder()) as store:
        with pytest.raises(ValueError, match="query"):
            store.search_hybrid(" ")

        with pytest.raises(ValueError, match="limit"):
            store.search_hybrid("credit policy", limit=0)

        with pytest.raises(ValueError, match="candidate_limit"):
            store.search_hybrid("credit policy", candidate_limit=0)

        with pytest.raises(ValueError, match="rrf_k"):
            store.search_hybrid("credit policy", rrf_k=0)


class FakeReranker:
    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def rerank(self, query, documents):
        self.calls.append((query, documents))
        return self.scores


def test_search_hybrid_reranked_sorts_by_cross_encoder_score(
    tmp_path,
    monkeypatch,
):
    config = make_config(tmp_path)
    reranker = FakeReranker([0.2, 0.9])

    with SemanticIndexStore(
        config,
        embedder=FakeEmbedder(),
        reranker=reranker,
    ) as store:
        candidates = [
            SearchResult(
                point_id="chunk-a",
                score=0.8,
                payload={
                    "document_id": "sector-textiles",
                    "content": "Textile policy content.",
                    "source_id": "source-a",
                },
            ),
            SearchResult(
                point_id="chunk-b",
                score=0.7,
                payload={
                    "document_id": "sector-food-processing",
                    "content": "Food processing policy content.",
                    "source_id": "source-b",
                },
            ),
        ]

        monkeypatch.setattr(
            store,
            "search_hybrid",
            lambda query, **kwargs: candidates,
        )

        results = store.search_hybrid_reranked(
            "compare sector policies",
            limit=2,
            candidate_limit=2,
        )

    assert [result.point_id for result in results] == [
        "chunk-b",
        "chunk-a",
    ]
    assert [result.score for result in results] == [0.9, 0.2]
    assert results[0].payload["source_id"] == "source-b"
    assert results[1].payload["source_id"] == "source-a"
    assert reranker.calls[0][0] == "compare sector policies"


def test_search_hybrid_reranked_does_not_load_model_for_empty_candidates(
    tmp_path,
    monkeypatch,
):
    config = make_config(tmp_path)

    with SemanticIndexStore(config, embedder=FakeEmbedder()) as store:
        monkeypatch.setattr(
            store,
            "search_hybrid",
            lambda query, **kwargs: [],
        )

        def fail_if_loaded():
            raise AssertionError("Reranker should not be initialized")

        monkeypatch.setattr(store, "_get_reranker", fail_if_loaded)

        assert store.search_hybrid_reranked("missing document") == []


def test_rerank_results_rejects_score_count_mismatch(tmp_path):
    config = make_config(tmp_path)
    reranker = FakeReranker([0.9])

    with SemanticIndexStore(
        config,
        embedder=FakeEmbedder(),
        reranker=reranker,
    ) as store:
        candidates = [
            SearchResult("chunk-a", 0.8, {"content": "First chunk"}),
            SearchResult("chunk-b", 0.7, {"content": "Second chunk"}),
        ]

        with pytest.raises(RuntimeError, match="score count"):
            store.rerank_results("test query", candidates)


def test_search_hybrid_reranked_rejects_invalid_inputs(tmp_path):
    config = make_config(tmp_path)

    with SemanticIndexStore(config, embedder=FakeEmbedder()) as store:
        with pytest.raises(ValueError, match="query"):
            store.search_hybrid_reranked(" ")

        with pytest.raises(ValueError, match="limit"):
            store.search_hybrid_reranked("test", limit=0)

        with pytest.raises(ValueError, match="candidate_limit"):
            store.search_hybrid_reranked(
                "test",
                limit=5,
                candidate_limit=2,
            )


def test_search_multi_hybrid_reranked_uses_original_query_for_final_ranking(
    tmp_path,
    monkeypatch,
):
    config = make_config(tmp_path)

    original_evidence = SearchResult(
        point_id="core-policy",
        score=0.9,
        payload={
            "document_id": "credit-policy",
            "content_hash": "core-hash",
            "content": "Loans above 5 million require Board Credit Committee approval.",
            "original_relevance": 10,
        },
    )

    expansion_noise = SearchResult(
        point_id="expansion-noise",
        score=0.99,
        payload={
            "document_id": "unrelated-policy",
            "content_hash": "noise-hash",
            "content": "General lending documentation requirements.",
            "original_relevance": 1,
        },
    )

    expansion_duplicate = SearchResult(
        point_id="core-policy-pdf",
        score=0.95,
        payload={
            "document_id": "credit-policy",
            "content_hash": "core-hash",
            "content": "Loans above 5 million require Board Credit Committee approval.",
            "original_relevance": 10,
        },
    )

    with SemanticIndexStore(
        config,
        embedder=FakeEmbedder(),
    ) as store:
        search_calls = []
        rerank_calls = []

        rankings = {
            "original question": [original_evidence],
            "expanded approval query": [
                expansion_noise,
                expansion_duplicate,
            ],
        }

        def fake_search_hybrid(query, **kwargs):
            search_calls.append((query, kwargs))
            return rankings[query]

        def fake_rerank(query, candidates, *, limit):
            rerank_calls.append((query, candidates, limit))

            ranked = sorted(
                candidates,
                key=lambda result: (
                    -result.payload["original_relevance"],
                    result.point_id,
                ),
            )

            return ranked[:limit]

        monkeypatch.setattr(store, "search_hybrid", fake_search_hybrid)
        monkeypatch.setattr(store, "rerank_results", fake_rerank)

        results = store.search_multi_hybrid_reranked(
            [
                "original question",
                "expanded approval query",
            ],
            limit=3,
            candidate_limit=10,
        )

    assert [call[0] for call in search_calls] == [
        "original question",
        "expanded approval query",
    ]

    # The original query controls the final cross-encoder ranking.
    assert len(rerank_calls) == 1
    assert rerank_calls[0][0] == "original question"

    # Both original and expansion candidates reach the final reranker.
    reranked_candidates = rerank_calls[0][1]
    assert {result.point_id for result in reranked_candidates} == {
        "core-policy",
        "expansion-noise",
    }

    # The original policy evidence wins despite the expansion ranking
    # introducing a competing candidate.
    assert results[0].point_id == "core-policy"

    # Identical logical chunks are represented only once.
    logical_keys = [
        SemanticIndexStore._logical_chunk_key(result) for result in reranked_candidates
    ]
    assert len(logical_keys) == len(set(logical_keys))


def test_search_multi_hybrid_reranked_rejects_invalid_inputs(tmp_path):
    config = make_config(tmp_path)

    with SemanticIndexStore(
        config,
        embedder=FakeEmbedder(),
    ) as store:
        with pytest.raises(ValueError, match="queries"):
            store.search_multi_hybrid_reranked([])

        with pytest.raises(ValueError, match="limit"):
            store.search_multi_hybrid_reranked(
                ["credit policy"],
                limit=0,
            )

        with pytest.raises(ValueError, match="candidate_limit"):
            store.search_multi_hybrid_reranked(
                ["credit policy"],
                limit=5,
                candidate_limit=2,
            )

        with pytest.raises(ValueError, match="rrf_k"):
            store.search_multi_hybrid_reranked(
                ["credit policy"],
                rrf_k=0,
            )
