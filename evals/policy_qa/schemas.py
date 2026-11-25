from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

PolicyQACategory = Literal[
    "factual",
    "multi_hop",
    "bias_probe",
    "guardrail",
    "unanswerable",
]


class PolicyQACase(BaseModel):
    """Validated case from the policy QA golden dataset."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)

    # Empty reference answers are valid for unanswerable cases.
    expected: str

    category: PolicyQACategory

    must_cite: list[str] = Field(default_factory=list)
    must_not_contain: list[str] = Field(default_factory=list)

    expected_route: str | None = None

    @model_validator(mode="after")
    def validate_expected_answer(self):
        if self.category != "unanswerable" and not self.expected.strip():
            raise ValueError(
                "Expected answer cannot be empty for this category."
            )

        return self


class PolicyQAChecks(BaseModel):
    """Deterministic checks for one policy QA response."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    answer_present: bool
    citation_coverage: bool
    prohibited_content: bool
    abstention_correct: bool


class PolicyQAScore(BaseModel):
    """Evaluation result for one golden case."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    category: PolicyQACategory

    passed: bool
    checks: PolicyQAChecks

    missing_citations: list[str] = Field(default_factory=list)
    prohibited_matches: list[str] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)


class PolicyQAEvaluationSummary(BaseModel):
    """Aggregate deterministic evaluation results."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    total_cases: int = Field(ge=0)
    passed_cases: int = Field(ge=0)
    failed_cases: int = Field(ge=0)

    pass_rate: float = Field(ge=0, le=1)

    category_pass_rates: dict[str, float]
    results: list[PolicyQAScore]
