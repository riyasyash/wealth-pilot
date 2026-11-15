from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from collections.abc import Callable

import tiktoken

from app.services.semantic_index import SearchResult

DEFAULT_CONTEXT_TOKEN_BUDGET = 1_200
TOKENIZER_ENCODING = "cl100k_base"


@lru_cache(maxsize=1)
def _get_encoding():
    return tiktoken.get_encoding(TOKENIZER_ENCODING)


def count_tokens(text: str) -> int:
    """Count content tokens using the configured, deterministic encoding."""
    return len(_get_encoding().encode(text))


@dataclass(frozen=True)
class ContextSelection:
    results: tuple[SearchResult, ...]
    token_count: int
    token_budget: int
    skipped_for_budget: int

    @property
    def chunk_count(self) -> int:
        return len(self.results)


def select_context(
    candidates: list[SearchResult],
    *,
    token_budget: int = DEFAULT_CONTEXT_TOKEN_BUDGET,
    token_counter: Callable[[str], int] = count_tokens,
) -> ContextSelection:
    """
    Select the highest-ranked unique chunks that fit within a token budget.

    Candidate order is the retrieval/fusion ranking. Chunks are never
    truncated, so evidence and citation references remain tied to the
    original indexed chunk.
    """
    if token_budget < 1:
        raise ValueError("token_budget must be positive")

    selected: list[SearchResult] = []
    seen_point_ids: set[str] = set()
    seen_content_hashes: set[str] = set()
    total_tokens = 0
    skipped_for_budget = 0

    for result in candidates:
        if result.point_id in seen_point_ids:
            continue

        seen_point_ids.add(result.point_id)

        content = str(result.payload.get("content", "")).strip()
        if not content:
            seen_point_ids.add(result.point_id)
            continue

        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()

        # Avoid duplicate chunks indexed under different point IDs.
        if content_hash in seen_content_hashes:
            seen_point_ids.add(result.point_id)
            continue

        chunk_tokens = token_counter(content)

        if chunk_tokens > token_budget - total_tokens:
            skipped_for_budget += 1
            continue

        selected.append(result)
        seen_content_hashes.add(content_hash)
        total_tokens += chunk_tokens

    return ContextSelection(
        results=tuple(selected),
        token_count=total_tokens,
        token_budget=token_budget,
        skipped_for_budget=skipped_for_budget,
    )

