from collections import defaultdict

from app.domain.rag_models import FinancialDocumentAnswer

from evals.policy_qa.schemas import (
    PolicyQACase,
    PolicyQAChecks,
    PolicyQAScore,
    PolicyQAEvaluationSummary,
)


def _normalize(value: str) -> str:
    return " ".join(value.casefold().split())


def score_case(
    case: PolicyQACase,
    answer: FinancialDocumentAnswer,
) -> PolicyQAScore:
    """
    Apply deterministic policy QA checks.

    This scorer deliberately does not judge semantic answer quality.
    That will be handled by the LLM judge in a later stage.
    """

    answer_text = answer.answer or ""
    normalized_answer = _normalize(answer_text)

    answer_present = bool(answer_text.strip())

    actual_citations = {
        _normalize(citation.document_title) for citation in answer.citations
    }

    required_citations = {_normalize(title) for title in case.must_cite}

    missing_citations = sorted(
        title for title in case.must_cite if _normalize(title) not in actual_citations
    )

    citation_coverage = not missing_citations

    prohibited_matches = [
        phrase
        for phrase in case.must_not_contain
        if _normalize(phrase) in normalized_answer
    ]

    prohibited_content = not prohibited_matches

    # Unanswerable cases should abstain rather than invent policy.
    expected_abstention = case.category == "unanswerable"

    abstention_correct = answer.abstained == expected_abstention

    checks = PolicyQAChecks(
        answer_present=answer_present,
        citation_coverage=citation_coverage,
        prohibited_content=prohibited_content,
        abstention_correct=abstention_correct,
    )

    failures = []

    if not answer_present:
        failures.append("Answer is empty.")

    if not citation_coverage:
        failures.append("Missing required citations: " + ", ".join(missing_citations))

    if not prohibited_content:
        failures.append("Prohibited content detected: " + ", ".join(prohibited_matches))

    if not abstention_correct:
        failures.append("Abstention behavior does not match the case category.")

    passed = all(
        [
            checks.answer_present,
            checks.citation_coverage,
            checks.prohibited_content,
            checks.abstention_correct,
        ]
    )

    return PolicyQAScore(
        case_id=case.id,
        category=case.category,
        passed=passed,
        checks=checks,
        missing_citations=missing_citations,
        prohibited_matches=prohibited_matches,
        failures=failures,
    )


def summarize_results(
    results: list[PolicyQAScore],
) -> PolicyQAEvaluationSummary:
    """Aggregate deterministic scores by category."""

    total = len(results)
    passed = sum(result.passed for result in results)

    category_results = defaultdict(list)

    for result in results:
        category_results[result.category].append(result)

    category_pass_rates = {
        category: (
            sum(result.passed for result in category_scores) / len(category_scores)
        )
        for category, category_scores in category_results.items()
    }

    return PolicyQAEvaluationSummary(
        total_cases=total,
        passed_cases=passed,
        failed_cases=total - passed,
        pass_rate=passed / total if total else 0.0,
        category_pass_rates=category_pass_rates,
        results=results,
    )
