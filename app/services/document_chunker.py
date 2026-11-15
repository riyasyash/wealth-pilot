from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class DocumentChunk:
    chunk_index: int
    content: str
    page_number: int | None = None
    heading_path: tuple[str, ...] = ()


def _split_oversized_paragraph(
    paragraph: str,
    max_chars: int,
) -> list[str]:
    """Split long paragraphs without dropping any source text."""

    sentences = re.split(r"(?<=[.!?])\s+", paragraph.strip())
    segments: list[str] = []
    current = ""

    for sentence in sentences:
        if len(sentence) > max_chars:
            if current:
                segments.append(current)
                current = ""

            remaining = sentence
            while len(remaining) > max_chars:
                split_at = remaining.rfind(" ", 0, max_chars)
                if split_at <= 0:
                    split_at = max_chars

                segments.append(remaining[:split_at].strip())
                remaining = remaining[split_at:].strip()

            if remaining:
                current = remaining
            continue

        candidate = f"{current} {sentence}".strip()
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                segments.append(current)
            current = sentence

    if current:
        segments.append(current)

    return segments


def _overlap_tail(text: str, overlap_chars: int) -> str:
    if overlap_chars <= 0:
        return ""

    tail = text[-overlap_chars:]
    first_space = tail.find(" ")

    return tail[first_space + 1 :] if first_space >= 0 else tail


def chunk_markdown(
    content: str,
    *,
    chunk_size_chars: int = 1600,
    overlap_chars: int = 200,
) -> list[DocumentChunk]:
    """
    Split Markdown into bounded chunks.

    Paragraph and heading boundaries are preferred. Oversized paragraphs
    are split at sentence or word boundaries. Adjacent chunks overlap.
    """

    if chunk_size_chars <= 0:
        raise ValueError("chunk_size_chars must be positive")

    if overlap_chars < 0 or overlap_chars >= chunk_size_chars:
        raise ValueError(
            "overlap_chars must be non-negative and smaller than chunk_size_chars"
        )

    normalized = content.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []

    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", normalized)
        if paragraph.strip()
    ]

    segments: list[str] = []
    for paragraph in paragraphs:
        if len(paragraph) <= chunk_size_chars:
            segments.append(paragraph)
        else:
            segments.extend(_split_oversized_paragraph(paragraph, chunk_size_chars))

    chunks: list[str] = []
    current = ""

    for segment in segments:
        candidate = f"{current}\n\n{segment}".strip()

        if len(candidate) <= chunk_size_chars:
            current = candidate
            continue

        if current:
            chunks.append(current)

        overlap = _overlap_tail(current, overlap_chars)
        candidate = f"{overlap}\n\n{segment}".strip()

        # A segment itself is always bounded by chunk_size_chars.
        current = candidate if len(candidate) <= chunk_size_chars else segment

    if current:
        chunks.append(current)

    return [
        DocumentChunk(chunk_index=index, content=chunk)
        for index, chunk in enumerate(chunks)
    ]


def chunk_document_pages(
    pages,
    *,
    chunk_size_chars: int = 1600,
    overlap_chars: int = 200,
) -> list[DocumentChunk]:
    """Chunk PDF pages independently while preserving page provenance."""
    chunks = []
    chunk_index = 0

    for page in pages:
        page_chunks = chunk_markdown(
            page.content,
            chunk_size_chars=chunk_size_chars,
            overlap_chars=overlap_chars,
        )

        for chunk in page_chunks:
            chunks.append(
                DocumentChunk(
                    chunk_index=chunk_index,
                    content=chunk.content,
                    page_number=page.page_number,
                )
            )
            chunk_index += 1

    return chunks
