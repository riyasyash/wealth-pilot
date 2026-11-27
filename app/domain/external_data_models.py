from datetime import date, datetime
from decimal import Decimal
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


class ExternalDataInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @field_validator("*")
    @classmethod
    def reject_non_finite_decimals(cls, value):
        if isinstance(value, Decimal) and not value.is_finite():
            raise ValueError("Decimal values must be finite")
        return value


class CreditBureauLookupInput(ExternalDataInput):
    """Look up the mock credit-bureau report for one applicant."""

    applicant_id: str = Field(
        pattern=r"^ASH-A-\d{5}$",
        description="WealthPilot applicant identifier.",
    )


class ApplicantProfileLookupInput(ExternalDataInput):
    """Look up a trusted applicant profile."""

    applicant_id: str = Field(
        pattern=r"^ASH-A-\d{5}$",
        description="WealthPilot applicant identifier.",
    )


class ApplicantProfile(BaseModel):
    """Verified financial profile from the applicant registry."""

    model_config = ConfigDict(extra="forbid")

    applicant_id: str
    business_name: str = Field(min_length=1)
    sector: str = Field(min_length=1)

    annual_revenue_inr: Decimal = Field(gt=0)
    ebitda_inr: Decimal = Field(ge=0)
    existing_debt_inr: Decimal = Field(ge=0)
    months_operating: int = Field(ge=0)

    source: Literal["mock_applicant_registry"] = "mock_applicant_registry"

    @model_validator(mode="after")
    def validate_financial_relationships(self):
        if self.ebitda_inr > self.annual_revenue_inr:
            raise ValueError("EBITDA cannot exceed annual revenue")
        return self


class CreditBureauReport(BaseModel):
    """Raw credit-bureau attributes and retrieval provenance."""

    model_config = ConfigDict(extra="forbid")

    applicant_id: str
    bureau_score: int = Field(ge=0)
    enquiries_last_6m: int = Field(ge=0)
    active_trade_lines: int = Field(ge=0)
    dpd_30_last_12m: int = Field(ge=0)
    dpd_90_ever: bool
    written_off_amount_inr: Decimal = Field(ge=0)
    report_pulled_on: date

    # Preserve the existing source field for backward compatibility.
    source: Literal["mock_credit_bureau"] = "mock_credit_bureau"

    # Retrieval provenance.
    provider_id: str = "primary"
    fallback_used: bool = False
    retrieval_attempts: int = Field(default=1, ge=1)


class BankStatementLookupInput(ExternalDataInput):
    """Look up statements within an explicit inclusive month range."""

    applicant_id: str = Field(
        pattern=r"^ASH-A-\d{5}$",
        description="WealthPilot applicant identifier.",
    )
    start_month: str = Field(
        pattern=r"^\d{4}-(0[1-9]|1[0-2])$",
        description="First month to include, YYYY-MM.",
    )
    end_month: str = Field(
        pattern=r"^\d{4}-(0[1-9]|1[0-2])$",
        description="Last month to include, YYYY-MM.",
    )

    @field_validator("start_month", "end_month")
    @classmethod
    def validate_month(cls, value: str) -> str:
        try:
            datetime.strptime(value, "%Y-%m")
        except ValueError as exc:
            raise ValueError("Month must be a valid YYYY-MM value") from exc
        return value

    @model_validator(mode="after")
    def validate_range(self):
        start = datetime.strptime(self.start_month, "%Y-%m")
        end = datetime.strptime(self.end_month, "%Y-%m")

        if end < start:
            raise ValueError("end_month must be on or after start_month")

        requested_months = (end.year - start.year) * 12 + end.month - start.month + 1
        if requested_months > 36:
            raise ValueError("A maximum of 36 months can be requested")

        return self


class BankStatementRecord(BaseModel):
    """One statement row. Multiple rows in a month remain separate."""

    model_config = ConfigDict(extra="forbid")

    statement_id: str
    applicant_id: str
    month: str
    inflow_inr: Decimal = Field(ge=0)
    outflow_inr: Decimal = Field(ge=0)
    closing_balance_inr: Decimal
    bounced_instruments: int = Field(ge=0)
    avg_daily_balance_inr: Decimal


class BankStatementAnalysis(BaseModel):
    """Statement records and an explicit account of observed coverage."""

    model_config = ConfigDict(extra="forbid")

    applicant_id: str
    start_month: str
    end_month: str

    requested_month_count: int
    available_month_count: int
    statement_count: int

    coverage_pct: Decimal
    coverage_status: Literal["no_data", "partial", "complete"]

    available_months: list[str]
    missing_months: list[str]
    duplicate_months: list[str]

    records: list[BankStatementRecord]

    data_quality_notes: list[str] = Field(default_factory=list)
    source: Literal["mock_bank_statements"] = "mock_bank_statements"
