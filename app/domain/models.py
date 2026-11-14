from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


class Sector(str, Enum):
    AUTO_COMPONENTS = "Auto Components"
    FOOD_PROCESSING = "Food Processing"
    IT_SERVICES = "IT Services"
    LIGHT_ENGINEERING = "Light Engineering"
    LOGISTICS = "Logistics"
    PHARMA_PACKAGING = "Pharma Packaging"
    RETAIL_TRADE = "Retail Trade"
    TEXTILES = "Textiles"


class IntakeChannel(str, Enum):
    WEB_FORM = "web_form"
    RELATIONSHIP_MANAGER_EMAIL = "relationship_manager_email"
    EMAIL = "email"
    API = "api"
    PARTNER_API = "partner_api"


class LoanApplication(BaseModel):
    model_config = ConfigDict(extra="forbid")

    application_id: str = Field(min_length=1)
    applicant_id: str = Field(min_length=1)

    business_name: str = Field(min_length=1)
    sector: Sector

    requested_amount_inr: Decimal = Field(gt=0)
    requested_tenor_months: int = Field(ge=1, le=120)

    purpose: str = Field(min_length=5)
    location: Optional[str] = None

    channel: IntakeChannel
    received_at: datetime
    business_seasonality: str | None = None

    @field_validator("application_id", "applicant_id")
    @classmethod
    def validate_id_format(cls, value: str) -> str:
        if not value.startswith("ASH-"):
            raise ValueError("Unexpected application identifier format")
        return value


class FinancialSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    annual_revenue_inr: Decimal = Field(gt=0)
    ebitda_inr: Decimal
    existing_debt_inr: Decimal = Field(ge=0)

    existing_annual_debt_service_inr: Decimal = Field(ge=0)

    current_assets_inr: Decimal = Field(ge=0)
    current_liabilities_inr: Decimal = Field(ge=0)

    months_operating: int = Field(ge=0)
    collateral_value_inr: Decimal = Field(ge=0)

    @model_validator(mode="after")
    def validate_financial_relationships(self):
        if self.ebitda_inr > self.annual_revenue_inr:
            raise ValueError("EBITDA cannot exceed annual revenue")

        return self


class ExtractedLoanApplication(BaseModel):
    """Fields extracted from applicant-provided information."""

    model_config = ConfigDict(extra="forbid")

    business_name: str | None = None
    sector: Sector | None = None

    requested_amount_inr: Decimal | None = Field(default=None, gt=0)
    requested_tenor_months: int | None = Field(default=None, ge=1, le=120)

    purpose: str | None = None
    location: str | None = None
    business_seasonality: str | None = Field(
        default=None,
        min_length=3,
        max_length=300,
    )


class ExtractedFinancialSnapshot(BaseModel):
    """Financial information extracted from applicant-provided documents."""

    model_config = ConfigDict(extra="forbid")

    annual_revenue_inr: Decimal | None = Field(default=None, gt=0)
    ebitda_inr: Decimal | None = None
    existing_debt_inr: Decimal | None = Field(default=None, ge=0)
    existing_annual_debt_service_inr: Decimal | None = Field(default=None, ge=0)
    current_assets_inr: Decimal | None = Field(default=None, ge=0)
    current_liabilities_inr: Decimal | None = Field(default=None, ge=0)
    months_operating: int | None = Field(default=None, ge=0)
    collateral_value_inr: Decimal | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_financial_relationships(self):
        if (
            self.ebitda_inr is not None
            and self.annual_revenue_inr is not None
            and self.ebitda_inr > self.annual_revenue_inr
        ):
            raise ValueError("EBITDA cannot exceed annual revenue")

        return self

    @property
    def missing_fields(self) -> list[str]:
        return [
            field_name
            for field_name in type(self).model_fields
            if getattr(self, field_name) is None
        ]

    @property
    def is_complete(self) -> bool:
        return not self.missing_fields

    def to_underwriting_snapshot(self) -> FinancialSnapshot:
        if not self.is_complete:
            raise ValueError(
                f"Financial snapshot is incomplete. "
                f"Missing fields: {self.missing_fields}"
            )

        return FinancialSnapshot.model_validate(self.model_dump())


class IntakeExtraction(BaseModel):
    """Structured output expected from the intake LLM."""

    model_config = ConfigDict(extra="forbid")

    loan_application: ExtractedLoanApplication
    financial_snapshot: ExtractedFinancialSnapshot


class ExtractionMetadata(BaseModel):
    provider: str
    model: str
    attempts: int = Field(ge=1)
    latency_ms: Optional[float] = None
    prompt_tokens: Optional[int] = Field(default=None, ge=0)
    completion_tokens: Optional[int] = Field(default=None, ge=0)
    cost_usd: Optional[float] = Field(default=None, ge=0)


class IntakeResult(BaseModel):
    loan_application: LoanApplication
    financial_snapshot: ExtractedFinancialSnapshot
    raw_narrative: str
    extraction_metadata: ExtractionMetadata
    validation_status: str = "validated"

    @property
    def missing_financial_fields(self) -> list[str]:
        return self.financial_snapshot.missing_fields

    @property
    def financial_information_complete(self) -> bool:
        return self.financial_snapshot.is_complete
