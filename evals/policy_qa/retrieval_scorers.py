from collections import defaultdict


def _normalize(value: str) -> str:
    return " ".join(value.casefold().split())


def score_retrieval(case, results, *, k: int = 5) -> dict:
    """Score retrieved document rankings against golden expected sources."""
    if k < 1:
        raise ValueError("k must be positive")

    expected = {_normalize(title): title for title in case.must_cite}

    if not expected:
        return {
            "case_id": case.id,
            "category": case.category,
            "applicable": False,
            "reason": "No expected source labels in the golden case.",
            "k": k,
        }

    # Deduplicate chunks by document title while preserving retrieval order.
    retrieved_titles = []
    seen_titles = set()

    for result in results:
        payload = (
            result.payload if hasattr(result, "payload") else result.get("payload", {})
        )
        title = payload.get("document_title")

        if not title:
            continue

        normalized = _normalize(title)

        if normalized not in seen_titles:
            seen_titles.add(normalized)
            retrieved_titles.append(title)

    top_k = retrieved_titles[:k]
    top_k_normalized = [_normalize(title) for title in top_k]

    matched_sources = [
        expected[title] for title in top_k_normalized if title in expected
    ]

    relevant_ranks = [
        index
        for index, title in enumerate(top_k_normalized, start=1)
        if title in expected
    ]

    hits = len(matched_sources)
    denominator = min(k, len(top_k))

    return {
        "case_id": case.id,
        "category": case.category,
        "applicable": True,
        "k": k,
        "expected_source_count": len(expected),
        "retrieved_document_count": len(top_k),
        "matched_sources": matched_sources,
        "missing_sources": sorted(
            title
            for normalized, title in expected.items()
            if normalized not in top_k_normalized
        ),
        "retrieved_titles": top_k,
        "precision_at_k": hits / denominator if denominator else 0.0,
        "recall_at_k": hits / len(expected),
        "reciprocal_rank": (1.0 / relevant_ranks[0] if relevant_ranks else 0.0),
        "hit_at_k": bool(relevant_ranks),
    }


def summarize_retrieval_results(results: list[dict]) -> dict:
    """Aggregate retrieval metrics, excluding cases without source labels."""
    applicable = [result for result in results if result["applicable"]]

    def mean(field):
        return (
            round(
                sum(result[field] for result in applicable) / len(applicable),
                4,
            )
            if applicable
            else 0.0
        )

    category_results = defaultdict(list)

    for result in applicable:
        category_results[result["category"]].append(result)

    category_metrics = {}

    for category, cases in sorted(category_results.items()):
        category_metrics[category] = {
            "evaluated_cases": len(cases),
            "precision_at_k": round(
                sum(case["precision_at_k"] for case in cases) / len(cases),
                4,
            ),
            "recall_at_k": round(
                sum(case["recall_at_k"] for case in cases) / len(cases),
                4,
            ),
            "mrr_at_k": round(
                sum(case["reciprocal_rank"] for case in cases) / len(cases),
                4,
            ),
            "hit_rate_at_k": round(
                sum(case["hit_at_k"] for case in cases) / len(cases),
                4,
            ),
        }

    return {
        "evaluated_cases": len(applicable),
        "skipped_cases": len(results) - len(applicable),
        "precision_at_k": mean("precision_at_k"),
        "recall_at_k": mean("recall_at_k"),
        "mrr_at_k": mean("reciprocal_rank"),
        "hit_rate_at_k": mean("hit_at_k"),
        "categories": category_metrics,
    }
