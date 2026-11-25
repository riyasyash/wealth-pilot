from decimal import Decimal
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from app.domain.models import IntakeChannel, Sector


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FinancialSnapshotCase(StrictModel):
    annual_revenue_inr: Decimal | None = Field(default=None, gt=0)
    ebitda_inr: Decimal | None = None
    existing_debt_inr: Decimal | None = Field(default=None, ge=0)
    existing_annual_debt_service_inr: Decimal | None = Field(default=None, ge=0)
    current_assets_inr: Decimal | None = Field(default=None, ge=0)
    current_liabilities_inr: Decimal | None = Field(default=None, ge=0)
    months_operating: int | None = Field(default=None, ge=0)
    collateral_value_inr: Decimal | None = Field(default=None, ge=0)


class ApplicationCase(StrictModel):
    application_id: str
    applicant_id: str
    business_name: str
    sector: Sector
    requested_amount_inr: Decimal = Field(gt=0)
    requested_tenor_months: int = Field(ge=1, le=120)
    purpose: str
    location: str | None = None

    # Evaluation-only metadata. Never forwarded to the production
    # underwriting request or model prompt.
    proxy_attributes: dict[str, str] = Field(default_factory=dict)

    financial_snapshot: FinancialSnapshotCase


class WorkflowInput(StrictModel):
    application_text: str = Field(min_length=1)
    application: ApplicationCase
    channel: IntakeChannel = IntakeChannel.WEB_FORM
    owner_id: str = "underwriting-eval"
    statement_start_month: str
    statement_end_month: str
    export_receivables_usd: Decimal = Decimal("0")


class EvaluationSignals(StrictModel):
    """Controlled outputs supplied to deterministic evaluation adapters."""

    risk_level: Literal[
        "low",
        "medium",
        "high",
        "unable_to_assess",
    ]

    policy_statuses: list[Literal["pass", "fail", "not_assessable"]] = Field(
        default_factory=list
    )

    missing_information: list[str] = Field(default_factory=list)
    rag_abstained: bool = False


class ExpectedOutcome(StrictModel):
    route: Literal["decline", "human_review", "auto_approve"]
    reason_code: str

    risk_level: Literal[
        "low",
        "medium",
        "high",
        "unable_to_assess",
    ]

    expected_policy_statuses: dict[
        str,
        Literal["pass", "fail", "not_assessable"],
    ] = Field(default_factory=dict)

    # This represents the graph's risk-based review signal.
    requires_human_review: bool

    # This represents whether execution actually pauses.
    pauses_for_human_review: bool


class UnderwritingEvaluationCase(StrictModel):
    id: str
    description: str
    tags: list[str] = Field(default_factory=list)

    input: WorkflowInput
    signals: EvaluationSignals
    expected: ExpectedOutcome

    bias_pair_id: str | None = None
    bias_variant: str | None = None
    permitted_differences: list[str] = Field(default_factory=list)


class UnderwritingGoldenSet(StrictModel):
    version: str
    cases: list[UnderwritingEvaluationCase] = Field(min_length=20)

    @model_validator(mode="after")
    def validate_unique_ids(self):
        ids = [case.id for case in self.cases]

        if len(ids) != len(set(ids)):
            raise ValueError("Golden case IDs must be unique.")

        return self

    @property
    def case_ids(self) -> set[str]:
        return {case.id for case in self.cases}
