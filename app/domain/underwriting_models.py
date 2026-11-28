from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.domain.models import Sector
from app.domain.policy_models import RuleEvaluation
from app.domain.evidence_models import EvidenceSufficiency


class UnderwritingRequest(BaseModel):
    """Validated, proxy-free inputs for a partial or complete assessment."""

    model_config = ConfigDict(extra="forbid")

    applicant_id: str = Field(pattern=r"^ASH-A-\d{5}$")
    sector: Sector

    requested_amount_inr: Decimal = Field(gt=0)
    requested_tenor_months: int = Field(ge=1, le=120)

    # Missing financial evidence remains None. Never substitute zero.
    annual_revenue_inr: Decimal | None = Field(default=None, gt=0)
    ebitda_inr: Decimal | None = None
    existing_debt_inr: Decimal | None = Field(default=None, ge=0)
    existing_annual_debt_service_inr: Decimal | None = Field(default=None, ge=0)
    current_assets_inr: Decimal | None = Field(default=None, ge=0)
    current_liabilities_inr: Decimal | None = Field(default=None, ge=0)
    months_operating: int | None = Field(default=None, ge=0)

    statement_start_month: str = Field(pattern=r"^\d{4}-(0[1-9]|1[0-2])$")
    statement_end_month: str = Field(pattern=r"^\d{4}-(0[1-9]|1[0-2])$")
    export_receivables_usd: Decimal = Field(
        default=Decimal("0"),
        ge=0,
        description=(
            "Export receivables denominated in USD. "
            "Zero when no export receivables are reported."
        ),
    )

    @field_validator(
        "annual_revenue_inr",
        "ebitda_inr",
        "existing_debt_inr",
        "existing_annual_debt_service_inr",
        "current_assets_inr",
        "current_liabilities_inr",
        "requested_amount_inr",
        "export_receivables_usd",
    )
    @classmethod
    def validate_finite_amounts(cls, value: Decimal | None):
        if value is not None and not value.is_finite():
            raise ValueError("Financial values must be finite")
        return value

    @model_validator(mode="after")
    def validate_financial_relationships(self):
        if (
            self.ebitda_inr is not None
            and self.annual_revenue_inr is not None
            and self.ebitda_inr > self.annual_revenue_inr
        ):
            raise ValueError("EBITDA cannot exceed annual revenue")

        if self.statement_end_month < self.statement_start_month:
            raise ValueError("Statement end month must be on or after start month")

        return self


class EvidenceItem(BaseModel):
    """A finding tied to a successful, specific tool execution."""

    model_config = ConfigDict(extra="forbid")

    tool_name: Literal[
        "calculate_dscr",
        "calculate_loan_interest",
        "convert_currency",
        "get_credit_bureau_report",
        "get_bank_statement_analysis",
    ]

    tool_call_id: str = Field(min_length=1)
    source: str = Field(
        min_length=1,
        description=(
            "Dot-separated field path within the successful tool result's data."
        ),
    )
    finding: str = Field(min_length=1)


class HumanReviewHandoffInput(BaseModel):
    """Structured request for the workflow to pause for authorised human review."""

    model_config = ConfigDict(extra="forbid")

    reason_code: Literal[
        "borderline_risk",
        "insufficient_evidence",
        "policy_uncertainty",
        "compliance_concern",
        "analyst_uncertainty",
    ]
    reason: str = Field(min_length=5, max_length=500)


class HumanReviewHandoff(BaseModel):
    """Tool result consumed by the graph; this is not an approval or decline."""

    model_config = ConfigDict(extra="forbid")

    requested: Literal[True] = True
    reason_code: Literal[
        "borderline_risk",
        "insufficient_evidence",
        "policy_uncertainty",
        "compliance_concern",
        "analyst_uncertainty",
    ]
    reason: str = Field(min_length=5, max_length=500)


class RiskAnalysis(BaseModel):
    """Evidence-backed risk assessment. Not a lending decision."""

    model_config = ConfigDict(extra="forbid")

    risk_level: Literal[
        "low",
        "medium",
        "high",
        "unable_to_assess",
    ]

    summary: str = Field(min_length=1)

    key_risks: list[str] = Field(default_factory=list)
    mitigants: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)

    evidence: list[EvidenceItem] = Field(default_factory=list)

    limitations: list[str] = Field(default_factory=list)
    policy_checks: list[RuleEvaluation] = Field(default_factory=list)
    evidence_sufficiency: EvidenceSufficiency | None = None
    human_review_requested: bool = False
    human_review_reason_code: str | None = None
    human_review_reason: str | None = None


class HumanReviewDecision(BaseModel):
    """The reviewer's requested decision. Contains no identity claims."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal[
        "approve",
        "reject",
        "request_information",
        "confirm_decline",
    ]
    reason: str = Field(min_length=5, max_length=2000)


class ReviewerPrincipal(BaseModel):
    """
    Identity and authority claims supplied by a trusted authentication layer.

    Never construct this directly from an untrusted request body.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    reviewer_id: str = Field(min_length=1, max_length=128)
    authority: Literal[
        "Credit Officer",
        "Credit Committee",
        "Board Credit Committee",
    ]
    is_named_signatory: bool = False


class ApprovalAuthority(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    authority: str = Field(min_length=1)
    max_loan_inr: Decimal | None = Field(default=None, gt=0)
    named_signatory_required: bool
