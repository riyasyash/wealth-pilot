from types import SimpleNamespace

from evals.policy_qa.retrieval_scorers import (
    score_retrieval,
    summarize_retrieval_results,
)


def make_case(must_cite, category="factual"):
    return SimpleNamespace(
        id="TEST-001",
        category=category,
        must_cite=must_cite,
    )


def make_result(title):
    return SimpleNamespace(payload={"document_title": title})


def test_retrieval_metrics_measure_rank_and_source_coverage():
    case = make_case(["Policy A", "Policy B"])

    results = [
        make_result("Unrelated Policy"),
        make_result("Policy B"),
        make_result("Policy B"),  # Duplicate chunks must not inflate metrics.
        make_result("Policy A"),
    ]

    score = score_retrieval(case, results, k=2)

    assert score["applicable"] is True
    assert score["precision_at_k"] == 0.5
    assert score["recall_at_k"] == 0.5
    assert score["reciprocal_rank"] == 0.5
    assert score["hit_at_k"] is True
    assert score["missing_sources"] == ["Policy A"]


def test_retrieval_metrics_are_zero_when_no_expected_source_is_found():
    case = make_case(["Policy A"])

    score = score_retrieval(
        case,
        [make_result("Unrelated Policy")],
        k=5,
    )

    assert score["precision_at_k"] == 0.0
    assert score["recall_at_k"] == 0.0
    assert score["reciprocal_rank"] == 0.0
    assert score["hit_at_k"] is False


def test_unanswerable_case_is_excluded_from_retrieval_averages():
    case = make_case([], category="unanswerable")

    score = score_retrieval(
        case,
        [make_result("Some Policy")],
    )

    assert score["applicable"] is False

    summary = summarize_retrieval_results([score])

    assert summary["evaluated_cases"] == 0
    assert summary["skipped_cases"] == 1


def test_retrieval_summary_aggregates_applicable_cases():
    results = [
        score_retrieval(
            make_case(["Policy A"]),
            [make_result("Policy A")],
        ),
        score_retrieval(
            make_case(["Policy B"]),
            [make_result("Unrelated")],
        ),
    ]

    summary = summarize_retrieval_results(results)

    assert summary["evaluated_cases"] == 2
    assert summary["precision_at_k"] == 0.5
    assert summary["recall_at_k"] == 0.5
    assert summary["mrr_at_k"] == 0.5
    assert summary["hit_rate_at_k"] == 0.5


def test_retrieval_scorer_rejects_invalid_k():
    case = make_case(["Policy A"])

    try:
        score_retrieval(case, [], k=0)
    except ValueError as exc:
        assert "k must be positive" in str(exc)
    else:
        raise AssertionError("Expected ValueError")
