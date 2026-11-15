import pytest

from app.services.context_selector import select_context
from app.services.semantic_index import SearchResult


def make_result(point_id: str, content: str) -> SearchResult:
    return SearchResult(
        point_id=point_id,
        score=0.9,
        payload={
            "document_id": "doc-a",
            "content": content,
        },
    )


def test_select_context_respects_token_budget():
    first = make_result("chunk-1", "Minimum DSCR is 1.30x.")
    second = make_result("chunk-2", "Working capital cycle is 90 days.")

    budget = count_words_for_test(first.payload["content"])

    selection = select_context(
        [first, second],
        token_budget=budget,
        token_counter=count_words_for_test,
    )

    assert selection.results == (first,)
    assert selection.token_count == budget
    assert selection.token_count <= selection.token_budget
    assert selection.skipped_for_budget == 1


def test_select_context_preserves_candidate_order():
    first = make_result("chunk-1", "First evidence.")
    second = make_result("chunk-2", "Second evidence.")
    third = make_result("chunk-3", "Third evidence.")

    budget = sum(
        count_words_for_test(item.payload["content"]) for item in (first, second, third)
    )

    selection = select_context(
        [first, second, third],
        token_budget=budget,
        token_counter=count_words_for_test,
    )

    assert selection.results == (first, second, third)


def test_select_context_deduplicates_point_ids():
    first = make_result("chunk-1", "Minimum DSCR is 1.30x.")
    duplicate_id = make_result("chunk-1", "Different text with same point ID.")

    selection = select_context(
        [first, duplicate_id],
        token_budget=100,
        token_counter=count_words_for_test,
    )

    assert selection.results == (first,)


def test_select_context_deduplicates_identical_content():
    first = make_result("chunk-1", "Minimum DSCR is 1.30x.")
    duplicate_content = make_result("chunk-2", "Minimum DSCR is 1.30x.")

    selection = select_context(
        [first, duplicate_content],
        token_budget=100,
        token_counter=count_words_for_test,
    )

    assert selection.results == (first,)


def test_select_context_skips_oversized_chunk_and_considers_later_chunks():
    oversized = make_result("large", "oversized " * 100)
    small = make_result("small", "DSCR is 1.30x.")

    budget = count_words_for_test(small.payload["content"])

    selection = select_context(
        [oversized, small],
        token_budget=budget,
        token_counter=count_words_for_test,
    )

    assert selection.results == (small,)
    assert selection.token_count == budget
    assert selection.skipped_for_budget == 1


def test_select_context_returns_empty_for_empty_candidates():
    selection = select_context(
        [],
        token_budget=100,
        token_counter=count_words_for_test,
    )

    assert selection.results == ()
    assert selection.token_count == 0
    assert selection.skipped_for_budget == 0


def test_select_context_rejects_non_positive_budget():
    with pytest.raises(ValueError, match="token_budget must be positive"):
        select_context(
            [],
            token_budget=0,
            token_counter=count_words_for_test,
        )


def test_select_context_does_not_select_empty_content():
    empty = make_result("empty", "   ")
    useful = make_result("useful", "DSCR is 1.30x.")

    selection = select_context(
        [empty, useful],
        token_budget=100,
        token_counter=count_words_for_test,
    )

    assert selection.results == (useful,)

def count_words_for_test(text: str) -> int:
    return len(text.split())