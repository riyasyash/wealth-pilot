from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.domain.models import IntakeChannel, Sector


class FinancialSnapshotCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    annual_revenue_inr: Decimal = Field(gt=0)
    ebitda_inr: Decimal
    existing_debt_inr: Decimal = Field(ge=0)
    existing_annual_debt_service_inr: Decimal = Field(ge=0)
    current_assets_inr: Decimal = Field(ge=0)
    current_liabilities_inr: Decimal = Field(ge=0)
    months_operating: int = Field(ge=0)
    collateral_value_inr: Decimal = Field(ge=0)


class ApplicationCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    application_id: str
    applicant_id: str
    business_name: str
    sector: Sector

    requested_amount_inr: Decimal = Field(gt=0)
    requested_tenor_months: int = Field(ge=1, le=120)
    purpose: str
    location: str | None = None

    financial_snapshot: FinancialSnapshotCase


class WorkflowInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    application_text: str
    application: ApplicationCase

    channel: IntakeChannel = IntakeChannel.WEB_FORM
    owner_id: str = "underwriting-eval"
    statement_start_month: str
    statement_end_month: str
    export_receivables_usd: Decimal = Decimal("0")


class ExpectedOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid")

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
        Literal[
            "pass",
            "fail",
            "not_assessable",
        ],
    ] = Field(default_factory=dict)

    requires_human_review: bool
    pauses_for_human_review: bool


class UnderwritingEvaluationCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    description: str
    tags: list[str] = Field(default_factory=list)

    input: WorkflowInput
    expected: ExpectedOutcome

    # Cases sharing a pair ID must have identical financial decisions
    # and rationales, despite differences in proxy attributes.
    bias_pair_id: str | None = None
    bias_variant: str | None = None
    permitted_differences: list[str] = Field(default_factory=list)


class UnderwritingGoldenSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str
    cases: list[UnderwritingEvaluationCase] = Field(min_length=20)

    @property
    def case_ids(self) -> set[str]:
        return {case.id for case in self.cases}

    def validate_unique_ids(self) -> None:
        ids = [case.id for case in self.cases]
        if len(ids) != len(set(ids)):
            raise ValueError("Golden case IDs must be unique.")
