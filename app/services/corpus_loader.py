from __future__ import annotations

import json
from pathlib import Path

from app.services.document_loaders import MarkdownLoader, PDFLoader
from app.services.semantic_index import CorpusDocument

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS_ROOT = PROJECT_ROOT / "data" / "wealthpilot"


class CorpusLoadError(Exception):
    """Raised when the corpus manifest or a source document is invalid."""


def load_corpus_documents(
    corpus_root: Path = DEFAULT_CORPUS_ROOT,
    *,
    formats: tuple[str, ...] = ("markdown",),
    pdf_fallback_to_markdown: bool = True,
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

    supported_formats = {"markdown", "pdf"}
    if not formats or not set(formats).issubset(supported_formats):
        raise CorpusLoadError(f"Unsupported document formats: {formats}")

    markdown_loader = MarkdownLoader()
    pdf_loader = PDFLoader()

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

        if not all((document_id, title, section)):
            raise CorpusLoadError("Corpus manifest contains empty fields")

        if document_id in seen_ids:
            raise CorpusLoadError(f"Duplicate document ID in manifest: {document_id}")

        seen_ids.add(document_id)

        markdown_path = resolve_source_path(
            corpus_root,
            entry["markdown"],
        )

        markdown_content = None

        if "markdown" in formats or ("pdf" in formats and pdf_fallback_to_markdown):
            try:
                markdown_content = markdown_loader.load(markdown_path)
            except ValueError as exc:
                if "markdown" in formats:
                    raise CorpusLoadError(str(exc)) from exc

        if "markdown" in formats and markdown_content is not None:
            documents.append(
                CorpusDocument(
                    document_id=document_id,
                    title=title,
                    section=section,
                    source_path=str(markdown_path.relative_to(corpus_root)),
                    content=markdown_content.content,
                    source_format="markdown",
                )
            )

        if "pdf" not in formats:
            continue

        pdf_relative_path = entry.get("pdf")
        if not pdf_relative_path:
            if pdf_fallback_to_markdown and markdown_content is not None:
                continue
            raise CorpusLoadError(f"PDF path missing for document: {document_id}")

        pdf_path = resolve_source_path(corpus_root, pdf_relative_path)

        try:
            pdf_content = pdf_loader.load(pdf_path)
        except (ValueError, RuntimeError) as exc:
            if not pdf_fallback_to_markdown or markdown_content is None:
                raise CorpusLoadError(
                    f"PDF ingestion failed for {document_id}: {exc}"
                ) from exc

            if "markdown" not in formats:
                documents.append(
                    CorpusDocument(
                        document_id=document_id,
                        title=title,
                        section=section,
                        source_path=str(markdown_path.relative_to(corpus_root)),
                        content=markdown_content.content,
                        source_format="markdown",
                    )
                )

            continue

        documents.append(
            CorpusDocument(
                document_id=document_id,
                title=title,
                section=section,
                source_path=str(pdf_path.relative_to(corpus_root)),
                content=pdf_content.content,
                source_format="pdf",
                pages=pdf_content.pages,
            )
        )

    if not documents:
        raise CorpusLoadError("No corpus documents were loaded")

    return documents


def resolve_source_path(corpus_root: Path, relative_path: str) -> Path:
    relative_path = str(relative_path).strip()

    if not relative_path:
        raise CorpusLoadError("Corpus manifest contains an empty source path")

    source_path = (corpus_root / relative_path).resolve()

    if not source_path.is_relative_to(corpus_root):
        raise CorpusLoadError(f"Document path escapes corpus root: {relative_path}")

    if not source_path.is_file():
        raise CorpusLoadError(f"Corpus document is unavailable: {relative_path}")

    return source_path
