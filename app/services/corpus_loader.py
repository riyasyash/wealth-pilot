from __future__ import annotations

import json
from pathlib import Path

from app.services.semantic_index import CorpusDocument

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS_ROOT = PROJECT_ROOT / "data" / "wealthpilot"


class CorpusLoadError(Exception):
    """Raised when the corpus manifest or a source document is invalid."""


def load_corpus_documents(
    corpus_root: Path = DEFAULT_CORPUS_ROOT,
) -> list[CorpusDocument]:
    corpus_root = corpus_root.resolve()
    manifest_path = corpus_root / "corpus" / "index.json"

    if not manifest_path.is_file():
        raise CorpusLoadError("Corpus manifest is unavailable")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CorpusLoadError("Corpus manifest could not be read") from exc

    if not isinstance(manifest, list) or not manifest:
        raise CorpusLoadError("Corpus manifest must be a non-empty list")

    documents: list[CorpusDocument] = []
    seen_ids: set[str] = set()

    for entry in manifest:
        if not isinstance(entry, dict):
            raise CorpusLoadError("Invalid corpus manifest entry")

        required = {"slug", "title", "section", "markdown"}
        if not required.issubset(entry):
            raise CorpusLoadError("Corpus manifest entry is missing required fields")

        document_id = str(entry["slug"]).strip()
        title = str(entry["title"]).strip()
        section = str(entry["section"]).strip()
        markdown_path = str(entry["markdown"]).strip()

        if not all((document_id, title, section, markdown_path)):
            raise CorpusLoadError("Corpus manifest contains empty fields")

        if document_id in seen_ids:
            raise CorpusLoadError(f"Duplicate document ID in manifest: {document_id}")

        seen_ids.add(document_id)

        source_path = (corpus_root / markdown_path).resolve()

        # Prevent manifest paths from escaping the corpus directory.
        if not source_path.is_relative_to(corpus_root):
            raise CorpusLoadError(f"Document path escapes corpus root: {markdown_path}")

        if not source_path.is_file():
            raise CorpusLoadError(f"Corpus document is unavailable: {markdown_path}")

        try:
            content = source_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise CorpusLoadError(
                f"Corpus document could not be read: {markdown_path}"
            ) from exc

        if not content.strip():
            raise CorpusLoadError(f"Corpus document is empty: {markdown_path}")

        documents.append(
            CorpusDocument(
                document_id=document_id,
                title=title,
                section=section,
                source_path=markdown_path,
                content=content,
            )
        )

    return documents
