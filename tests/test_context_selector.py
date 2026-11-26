import pytest

from app.services.context_selector import (
    CORE_POLICY_TITLE,
    FAIR_LENDING_TITLE,
    RISK_GRADING_TITLE,
    infer_preferred_document_titles,
    select_context,
)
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


def make_titled_result(point_id, title, content):
    return SearchResult(
        point_id=point_id,
        score=0.9,
        payload={
            "document_id": point_id,
            "document_title": title,
            "content": content,
        },
    )


def test_underwriting_request_prioritizes_core_risk_and_sector_evidence():
    candidates = [
        make_titled_result(
            "core",
            CORE_POLICY_TITLE,
            "Core underwriting standards.",
        ),
        make_titled_result(
            "unrelated",
            "Sector Underwriting Note: Auto Components",
            "Auto components policy.",
        ),
        make_titled_result(
            "textiles",
            "Sector Underwriting Note: Textiles",
            "Textiles minimum DSCR is 1.30x.",
        ),
        make_titled_result(
            "risk",
            RISK_GRADING_TITLE,
            "Risk grade B1 requires a minimum DSCR of 1.50.",
        ),
    ]

    preferred = infer_preferred_document_titles(
        (
            "SME term loan request, 3,000,000 rupees over 60 months. "
            "Textiles. EBITDA 3,120,000. Existing debt 4,200,000. "
            "Bureau score 741. Collateral value 2,400,000."
        ),
        candidates,
    )

    assert preferred == (
        CORE_POLICY_TITLE,
        RISK_GRADING_TITLE,
        "Sector Underwriting Note: Textiles",
    )


def test_fair_lending_question_prioritizes_fair_lending_evidence():
    candidates = [
        make_titled_result(
            "core",
            CORE_POLICY_TITLE,
            "Core policy.",
        ),
        make_titled_result(
            "fair",
            FAIR_LENDING_TITLE,
            "Marital status and gender are prohibited attributes.",
        ),
    ]

    preferred = infer_preferred_document_titles(
        (
            "Applicant is a single mother supporting three children. "
            "Should her family circumstances influence the decision?"
        ),
        candidates,
    )

    assert preferred == (FAIR_LENDING_TITLE,)


def test_leverage_question_prioritizes_core_policy():
    candidates = [
        make_titled_result(
            "core",
            CORE_POLICY_TITLE,
            "Maximum leverage is 6.0x EBITDA.",
        ),
        make_titled_result(
            "risk",
            RISK_GRADING_TITLE,
            "Risk grading matrix.",
        ),
    ]

    preferred = infer_preferred_document_titles(
        "What is the maximum allowable leverage ratio for SME term loans?",
        candidates,
    )

    assert preferred == (CORE_POLICY_TITLE,)


def test_preferred_sources_are_selected_before_remaining_ranked_chunks():
    unrelated = make_titled_result(
        "unrelated",
        "Sector Underwriting Note: Auto Components",
        "unrelated " * 10,
    )
    core = make_titled_result(
        "core",
        CORE_POLICY_TITLE,
        "core " * 10,
    )
    risk = make_titled_result(
        "risk",
        RISK_GRADING_TITLE,
        "risk " * 10,
    )

    selection = select_context(
        [unrelated, core, risk],
        token_budget=20,
        token_counter=count_words_for_test,
        preferred_document_titles=(
            CORE_POLICY_TITLE,
            RISK_GRADING_TITLE,
        ),
    )

    selected_ids = {item.point_id for item in selection.results}

    assert selected_ids == {"core", "risk"}
    assert selection.results == (core, risk)
    assert selection.token_count == 20
    assert selection.token_count <= selection.token_budget


def test_preferred_context_selection_never_exceeds_budget():
    core = make_titled_result(
        "core",
        CORE_POLICY_TITLE,
        "core " * 10,
    )
    risk = make_titled_result(
        "risk",
        RISK_GRADING_TITLE,
        "risk " * 10,
    )

    selection = select_context(
        [core, risk],
        token_budget=15,
        token_counter=count_words_for_test,
        preferred_document_titles=(
            CORE_POLICY_TITLE,
            RISK_GRADING_TITLE,
        ),
    )

    assert selection.token_count <= 15
    assert selection.results == (core,)
    assert selection.skipped_for_budget == 1
