from __future__ import annotations

from pathlib import Path

from app.services.document_loaders.base import LoadedContent


class MarkdownLoader:
    def load(self, path: Path) -> LoadedContent:
        try:
            content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise ValueError(
                f"Markdown document could not be read: {path}"
            ) from exc

        if not content.strip():
            raise ValueError(f"Markdown document is empty: {path}")

        return LoadedContent(
            content=content,
            source_format="markdown",
        )