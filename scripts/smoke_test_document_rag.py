from __future__ import annotations

import json
import shutil
from pathlib import Path
from app.core.config import LLMConfig
from app.core.llm import LLMClient
from app.services.corpus_loader import load_corpus_documents
from app.services.semantic_index import SemanticIndexConfig, SemanticIndexStore
from app.services.financial_document_rag import FinancialDocumentRAG


def print_result(name: str, result) -> None:
    print(f"\n{'=' * 70}")
    print(name)
    print("=" * 70)
    print(f"Abstained: {result.abstained}")
    print(f"Answer: {result.answer}")
    print("Citations:")

    for citation in result.citations:
        print(
            json.dumps(
                citation.model_dump(),
                indent=2,
            )
        )


def main() -> None:
    # 1. Load the actual Markdown corpus.
    documents = load_corpus_documents(formats=("markdown",))
    print(f"Loaded {len(documents)} corpus documents")

    # 2. Open the real persistent Qdrant index.
    smoke_index_path = Path("data/wealthpilot/runtime/qdrant-rag-smoke")

    # This directory is exclusively for the disposable smoke-test index.
    if smoke_index_path.exists():
        shutil.rmtree(smoke_index_path)

    store = SemanticIndexStore(
        SemanticIndexConfig(
            storage_path=smoke_index_path,
            collection_name="wealthpilot_documents_rag_smoke",
        )
    )

    try:
        # Re-indexing is safe: the index uses stable point IDs and upserts.
        chunks = store.index_documents(documents)
        print(f"Indexed {chunks} chunks")

        # Verify every indexed point has the required citation metadata.
        offset = None
        invalid_points = []

        while True:
            records, offset = store.client.scroll(
                collection_name=store.config.collection_name,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )

            for record in records:
                payload = record.payload or {}

                required_fields = [
                    "source_id",
                    "document_id",
                    "document_title",
                    "source_path",
                    "chunk_index",
                    "content",
                ]

                missing = [
                    field for field in required_fields
                    if payload.get(field) is None
                ]

                if missing:
                    invalid_points.append({
                        "point_id": str(record.id),
                        "missing": missing,
                    })

            if offset is None:
                break

        assert not invalid_points, (
            f"Invalid indexed chunks: {invalid_points}"
        )

        # 3. Use the real configured LLM provider.
        llm = LLMClient(LLMConfig.from_env())

        rag = FinancialDocumentRAG(
            llm=llm,
            store=store,
            token_budget=1200,
            candidate_limit=30,
        )

        # TEST 1: Direct factual lookup.
        result = rag.answer(
            "What is the mandatory minimum DSCR for textiles SME lending?"
        )
        print_result("TEST 1: Textiles DSCR", result)

        assert not result.abstained
        assert "1.30x" in result.answer
        assert any(c.document_id == "sector-textiles" for c in result.citations)

        # TEST 2: Comparison across two source documents.
        result = rag.answer(
            "Compare the mandatory minimum DSCR requirements "
            "for textiles and food processing SME lending."
        )
        print_result("TEST 2: Cross-sector DSCR comparison", result)

        assert not result.abstained
        assert "1.30x" in result.answer
        assert "1.25x" in result.answer

        cited_documents = {citation.document_id for citation in result.citations}
        assert "sector-textiles" in cited_documents
        assert "sector-food-processing" in cited_documents

        # TEST 3: Question the corpus cannot answer.
        result = rag.answer(
            "Does Ashva Capital's policy permit cryptocurrency "
            "as collateral for SME lending?"
        )
        print_result("TEST 3: Unanswerable question", result)

        assert result.abstained
        assert result.citations == []

        print("\nAll end-to-end smoke tests passed.")

    finally:
        store.close()


if __name__ == "__main__":
    main()
