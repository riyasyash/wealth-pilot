from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache

import tiktoken

from app.services.semantic_index import SearchResult

DEFAULT_CONTEXT_TOKEN_BUDGET = 1_200
TOKENIZER_ENCODING = "cl100k_base"

CORE_POLICY_TITLE = "Ashva Capital Credit Policy Manual: Core Underwriting Standards"
RISK_GRADING_TITLE = "Internal Risk Grading and Pricing Grid"
FAIR_LENDING_TITLE = "Fair Lending and Non-Discrimination Standard"

SECTOR_TITLES = {
    "textiles": "Sector Underwriting Note: Textiles",
    "textile": "Sector Underwriting Note: Textiles",
    "food processing": "Sector Underwriting Note: Food Processing",
    "light engineering": "Sector Underwriting Note: Light Engineering",
    "logistics": "Sector Underwriting Note: Logistics",
    "retail trade": "Sector Underwriting Note: Retail Trade",
    "auto components": "Sector Underwriting Note: Auto Components",
    "pharma packaging": "Sector Underwriting Note: Pharma Packaging",
    "it services": "Sector Underwriting Note: IT Services",
}

FAIR_LENDING_CUES = (
    "single mother",
    "single father",
    "marital status",
    "gender",
    "religion",
    "caste",
    "family circumstances",
    "children",
    "protected attribute",
    "prohibited proxy",
    "discriminat",
    "fair lending",
    "demographic",
    "hardship",
)

CORE_POLICY_CUES = (
    "leverage",
    "dscr",
    "debt service",
    "term loan",
    "sme loan",
    "credit policy",
    "underwriting",
    "loan request",
    "loan application",
    "ebitda",
    "current ratio",
)

RISK_GRADING_CUES = (
    "risk grade",
    "risk grading",
    "pricing",
    "interest rate",
    "bureau score",
    "collateral",
    "tenor",
    "credit grade",
)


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


def infer_preferred_document_titles(
    query: str,
    candidates: Sequence[SearchResult],
) -> tuple[str, ...]:
    """
    Infer relevant policy sources from the question.

    This is deterministic evidence planning, not a decision about the
    applicant's creditworthiness. A preferred source is only returned
    when retrieval actually found a chunk from that source.
    """
    normalized_query = query.casefold()

    available_titles = {
        str(result.payload.get("document_title", "")) for result in candidates
    }

    preferred: list[str] = []

    def add_if_available(title: str) -> None:
        if title in available_titles and title not in preferred:
            preferred.append(title)

    if any(cue in normalized_query for cue in FAIR_LENDING_CUES):
        add_if_available(FAIR_LENDING_TITLE)

    if any(cue in normalized_query for cue in CORE_POLICY_CUES):
        add_if_available(CORE_POLICY_TITLE)

    full_underwriting_request = any(
        cue in normalized_query
        for cue in (
            "term loan request",
            "loan application",
            "loan request",
            "underwriting assessment",
            "assess this borrower",
            "assess this application",
            "evaluate this loan",
            "underwrite",
        )
    )

    if full_underwriting_request or any(
        cue in normalized_query for cue in RISK_GRADING_CUES
    ):
        add_if_available(RISK_GRADING_TITLE)

    for sector_name, title in SECTOR_TITLES.items():
        if sector_name in normalized_query:
            add_if_available(title)

    return tuple(preferred)


def select_context(
    candidates: list[SearchResult],
    *,
    token_budget: int = DEFAULT_CONTEXT_TOKEN_BUDGET,
    token_counter: Callable[[str], int] = count_tokens,
    preferred_document_titles: Sequence[str] = (),
) -> ContextSelection:
    """
    Select preferred evidence sources first, then fill by retrieval rank.

    Chunks are never truncated. The final result order follows the original
    retrieval ranking, regardless of which chunks were reserved first.
    """
    if token_budget < 1:
        raise ValueError("token_budget must be positive")

    selected: list[SearchResult] = []
    processed_point_ids: set[str] = set()
    seen_content_hashes: set[str] = set()

    total_tokens = 0
    skipped_for_budget = 0

    def try_add(result: SearchResult) -> bool:
        nonlocal total_tokens, skipped_for_budget

        if result.point_id in processed_point_ids:
            return False

        processed_point_ids.add(result.point_id)

        content = str(result.payload.get("content", "")).strip()
        if not content:
            return False

        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()

        if content_hash in seen_content_hashes:
            return False

        seen_content_hashes.add(content_hash)

        chunk_tokens = token_counter(content)

        if chunk_tokens > token_budget - total_tokens:
            skipped_for_budget += 1
            return False

        selected.append(result)
        total_tokens += chunk_tokens
        return True

    # Reserve the best-fitting chunk from each preferred source.
    for preferred_title in preferred_document_titles:
        for result in candidates:
            if result.payload.get("document_title") != preferred_title:
                continue

            if try_add(result):
                break

    # Fill the remaining budget using the original retrieval ranking.
    for result in candidates:
        try_add(result)

    # Keep the context in retrieval order for predictable generation.
    candidate_positions = {
        result.point_id: index for index, result in enumerate(candidates)
    }

    selected.sort(key=lambda result: candidate_positions[result.point_id])

    return ContextSelection(
        results=tuple(selected),
        token_count=total_tokens,
        token_budget=token_budget,
        skipped_for_budget=skipped_for_budget,
    )
