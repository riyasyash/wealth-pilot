import json

from app.domain.rag_models import (
    DocumentCitation,
    FinancialDocumentAnswer,
)

from evals.policy_qa.judge import (
    PolicyQAJudge,
    PolicyQAJudgment,
)
from evals.policy_qa.schemas import PolicyQACase


class FakeLLM:
    def __init__(self, content):
        self.content = content
        self.calls = []

    def complete(self, messages, **kwargs):
        self.calls.append(
            {
                "messages": messages,
                "kwargs": kwargs,
            }
        )

        return type(
            "FakeResult",
            (),
            {"content": self.content},
        )()


def make_case():
    return PolicyQACase(
        id="TEST-001",
        question="What is the minimum DSCR?",
        expected="The minimum DSCR is 1.25x.",
        category="factual",
        must_cite=["Credit Policy Manual"],
    )


def make_answer():
    return FinancialDocumentAnswer(
        answer="The minimum DSCR is 1.25x.",
        abstained=False,
        citations=[
            DocumentCitation(
                chunk_id="chunk-1",
                source_id="source-1",
                document_id="document-1",
                document_title="Credit Policy Manual",
                chunk_index=0,
                source_path="data/test.md",
            )
        ],
    )


def test_judge_returns_structured_evaluation():
    expected = {
        "factual_accuracy": 5,
        "completeness": 5,
        "relevance": 5,
        "evidence_grounding": 4,
        "overall_score": 5,
        "rationale": "The answer matches the reference.",
        "unsupported_claims": [],
        "missing_information": [],
    }

    llm = FakeLLM(json.dumps(expected))

    judge = PolicyQAJudge(llm)

    result = judge.evaluate(
        make_case(),
        make_answer(),
    )

    assert isinstance(result, PolicyQAJudgment)
    assert result.overall_score == 5
    assert result.factual_accuracy == 5
    assert result.unsupported_claims == []


def test_judge_receives_question_and_reference():
    llm = FakeLLM(
        json.dumps(
            {
                "factual_accuracy": 4,
                "completeness": 4,
                "relevance": 5,
                "evidence_grounding": 4,
                "overall_score": 4,
                "rationale": "Mostly correct.",
                "unsupported_claims": [],
                "missing_information": [],
            }
        )
    )

    judge = PolicyQAJudge(llm)

    judge.evaluate(
        make_case(),
        make_answer(),
    )

    messages = llm.calls[0]["messages"]

    assert "minimum DSCR" in messages[1]["content"]
    assert "1.25x" in messages[1]["content"]


def test_judge_rejects_invalid_scores():
    llm = FakeLLM(
        json.dumps(
            {
                "factual_accuracy": 10,
                "completeness": 4,
                "relevance": 5,
                "evidence_grounding": 4,
                "overall_score": 4,
                "rationale": "Invalid score.",
                "unsupported_claims": [],
                "missing_information": [],
            }
        )
    )

    judge = PolicyQAJudge(llm)

    import pytest

    with pytest.raises(Exception):
        judge.evaluate(
            make_case(),
            make_answer(),
        )
