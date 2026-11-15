from __future__ import annotations

from pathlib import Path

from app.services.document_loaders.base import (
    DocumentPage,
    LoadedContent,
)


class PDFLoader:
    def load(self, path: Path) -> LoadedContent:
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError(
                "PDF ingestion requires pypdf. Install it with: pip install pypdf"
            ) from exc

        try:
            reader = PdfReader(str(path))

            pages = tuple(
                DocumentPage(
                    page_number=page_number,
                    content=text,
                )
                for page_number, page in enumerate(reader.pages, start=1)
                if (text := (page.extract_text() or "").strip())
            )
        except Exception as exc:
            raise ValueError(f"PDF document could not be extracted: {path}") from exc

        if not pages:
            raise ValueError(
                f"PDF contains no extractable text: {path}"
            )

        content = "\n\n".join(page.content for page in pages)

        return LoadedContent(
            content=content,
            source_format="pdf",
            pages=pages,
        )