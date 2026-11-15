from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.services.corpus_loader import (
    DEFAULT_CORPUS_ROOT,
    load_corpus_documents,
)
from app.services.semantic_index import (
    SemanticIndexConfig,
    SemanticIndexStore,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Index the Wealth Pilot domain corpus in Qdrant."
    )

    parser.add_argument(
        "--corpus-root",
        type=Path,
        default=DEFAULT_CORPUS_ROOT,
    )
    parser.add_argument(
        "--qdrant-path",
        type=Path,
        default=Path("data/wealthpilot/runtime/qdrant"),
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        choices=["markdown", "pdf"],
        default=["markdown"],
        help="Document formats to index.",
    )

    parser.add_argument(
        "--no-pdf-fallback",
        action="store_true",
        help="Fail if PDF ingestion fails instead of falling back to Markdown.",
    )
    args = parser.parse_args()

    documents = load_corpus_documents(
        args.corpus_root,
        formats=tuple(args.formats),
        pdf_fallback_to_markdown=not args.no_pdf_fallback,
    )

    config = SemanticIndexConfig(storage_path=args.qdrant_path)

    print("=== WEALTH PILOT CORPUS INDEXING ===")
    print(f"Documents discovered: {len(documents)}")
    print(f"Qdrant storage      : {config.storage_path}")
    print(f"Embedding model     : {config.embedding_model}")

    with SemanticIndexStore(config) as store:
        total_chunks = 0

        for document in documents:
            chunk_count = store.index_document(document)
            total_chunks += chunk_count

            print(
                f"{document.document_id:28} "
                f"section={document.section:16} "
                f"chunks={chunk_count}"
            )

        print()
        print(f"Documents indexed: {len(documents)}")
        print(f"Chunks indexed   : {total_chunks}")
        print(f"Points in Qdrant : {store.count()}")

    print("\nINDEXING COMPLETE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
