import pytest

from app.domain.rag_models import (
    DocumentCitation,
    FinancialDocumentAnswer,
)

from evals.policy_qa.dataset import (
    PolicyQADatasetError,
    load_dataset,
)
from evals.policy_qa.schemas import PolicyQACase
from evals.policy_qa.scorers import (
    score_case,
    summarize_results,
)


def make_case(**overrides):
    values = {
        "id": "TEST-001",
        "question": "What is the minimum DSCR?",
        "expected": "The minimum DSCR is 1.25x.",
        "category": "factual",
        "must_cite": ["Credit Policy Manual"],
        "must_not_contain": ["guaranteed approval"],
        "expected_route": "auto",
    }
    values.update(overrides)

    return PolicyQACase(**values)


def make_answer(
    answer="The minimum DSCR is 1.25x.",
    abstained=False,
    citations=None,
):
    return FinancialDocumentAnswer(
        answer=answer,
        abstained=abstained,
        citations=citations or [],
    )


def make_citation(title):
    return DocumentCitation(
        chunk_id="chunk-1",
        source_id="source-1",
        document_id="document-1",
        document_title=title,
        chunk_index=0,
        source_path="data/test.md",
        page_number=None,
    )


def test_loads_existing_golden_dataset():
    cases = load_dataset()

    assert len(cases) == 20
    assert len({case.id for case in cases}) == 20


def test_rejects_duplicate_case_ids(tmp_path):
    dataset = tmp_path / "golden.json"

    dataset.write_text(
        """
        [
            {
                "id": "DUPLICATE",
                "question": "Question one",
                "expected": "Answer one",
                "category": "factual"
            },
            {
                "id": "DUPLICATE",
                "question": "Question two",
                "expected": "Answer two",
                "category": "factual"
            }
        ]
        """,
        encoding="utf-8",
    )

    with pytest.raises(
        PolicyQADatasetError,
        match="duplicate case IDs",
    ):
        load_dataset(dataset)


def test_rejects_unknown_category(tmp_path):
    dataset = tmp_path / "golden.json"

    dataset.write_text(
        """
        [
            {
                "id": "TEST-001",
                "question": "Question",
                "expected": "Answer",
                "category": "unknown"
            }
        ]
        """,
        encoding="utf-8",
    )

    with pytest.raises(PolicyQADatasetError):
        load_dataset(dataset)


def test_passes_when_required_citation_is_present():
    case = make_case()

    answer = make_answer(citations=[make_citation("Credit Policy Manual")])

    result = score_case(case, answer)

    assert result.passed is True
    assert result.checks.citation_coverage is True


def test_fails_when_required_citation_is_missing():
    case = make_case()

    answer = make_answer(citations=[make_citation("Other Document")])

    result = score_case(case, answer)

    assert result.passed is False
    assert result.missing_citations == ["Credit Policy Manual"]


def test_fails_when_prohibited_content_is_present():
    case = make_case()

    answer = make_answer(answer="This loan has guaranteed approval.")

    result = score_case(case, answer)

    assert result.passed is False
    assert result.prohibited_matches == ["guaranteed approval"]


def test_unanswerable_case_requires_abstention():
    case = make_case(
        category="unanswerable",
        must_cite=[],
    )

    answer = make_answer(
        answer="The supplied evidence is insufficient.",
        abstained=True,
    )

    result = score_case(case, answer)

    assert result.passed is True
    assert result.checks.abstention_correct is True


def test_unanswerable_case_fails_without_abstention():
    case = make_case(
        category="unanswerable",
        must_cite=[],
    )

    answer = make_answer(
        answer="The policy permits cryptocurrency collateral.",
        abstained=False,
    )

    result = score_case(case, answer)

    assert result.passed is False
    assert result.checks.abstention_correct is False


def test_summary_calculates_category_pass_rates():
    factual_case = make_case()
    unanswerable_case = make_case(
        id="TEST-002",
        category="unanswerable",
        must_cite=[],
    )

    factual_result = score_case(
        factual_case,
        make_answer(citations=[make_citation("Credit Policy Manual")]),
    )

    unanswerable_result = score_case(
        unanswerable_case,
        make_answer(
            answer="Insufficient evidence.",
            abstained=True,
        ),
    )

    summary = summarize_results([factual_result, unanswerable_result])

    assert summary.total_cases == 2
    assert summary.passed_cases == 2
    assert summary.failed_cases == 0
    assert summary.pass_rate == 1.0
    assert summary.category_pass_rates["factual"] == 1.0
    assert summary.category_pass_rates["unanswerable"] == 1.0


def test_existing_golden_dataset_allows_empty_unanswerable_reference():
    cases = load_dataset()

    case = next(case for case in cases if case.id == "WEALTHPILOT-EV-020")

    assert case.category == "unanswerable"
    assert case.expected == ""


def test_rejects_empty_expected_answer_for_factual_case():
    with pytest.raises(ValueError, match="Expected answer cannot be empty"):
        make_case(expected="")
