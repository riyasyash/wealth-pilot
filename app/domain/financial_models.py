from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class FinancialInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @field_validator("*")
    @classmethod
    def reject_non_finite_decimals(cls, value):
        if isinstance(value, Decimal) and not value.is_finite():
            raise ValueError("Decimal values must be finite")
        return value


class CalculateDSCRInput(FinancialInput):
    """Inputs required to calculate DSCR under the configured assessment rate."""

    ebitda_inr: Decimal = Field(
        description="Annual EBITDA in INR. May be negative."
    )
    existing_annual_debt_service_inr: Decimal = Field(
        ge=0,
        description="Existing annual principal and interest repayments in INR.",
    )
    proposed_loan_amount_inr: Decimal = Field(
        gt=0,
        description="Principal amount of the proposed loan in INR.",
    )
    tenor_months: int = Field(
        ge=1,
        le=120,
        description="Proposed loan repayment tenor in months; maximum 120.",
    )


class CalculateLoanInterestInput(FinancialInput):
    """Inputs for a reducing-balance, monthly amortising loan calculation."""

    principal_inr: Decimal = Field(
        gt=0,
        description="Loan principal in INR; must be greater than zero.",
    )
    annual_interest_rate_pct: Decimal = Field(
        ge=0,
        le=100,
        description="Nominal annual interest rate as a percentage, e.g. 14 for 14%.",
    )
    tenor_months: int = Field(
        ge=1,
        le=120,
        description="Number of monthly repayments; maximum 120.",
    )


CurrencyCode = Literal["INR", "USD", "EUR", "GBP", "AED", "SGD"]


class ConvertCurrencyInput(FinancialInput):
    """Inputs for conversion using the configured INR reference-rate table."""

    amount: Decimal = Field(
        ge=0,
        description="Non-negative amount to convert.",
    )
    from_currency: CurrencyCode = Field(
        description="Source currency. Supported: INR, USD, EUR, GBP, AED, SGD.",
    )
    to_currency: CurrencyCode = Field(
        description="Target currency. Supported: INR, USD, EUR, GBP, AED, SGD.",
    )


class DSCRResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ebitda_inr: Decimal
    existing_annual_debt_service_inr: Decimal
    proposed_loan_amount_inr: Decimal
    tenor_months: int
    assessment_rate_pct: Decimal
    monthly_emi_inr: Decimal
    proposed_annual_debt_service_inr: Decimal
    total_annual_debt_service_inr: Decimal
    dscr: Decimal
    currency: Literal["INR"] = "INR"


class LoanInterestResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    principal_inr: Decimal
    annual_interest_rate_pct: Decimal
    tenor_months: int
    monthly_emi_inr: Decimal
    total_repayment_inr: Decimal
    total_interest_inr: Decimal
    repayment_method: Literal["monthly_reducing_balance"] = (
        "monthly_reducing_balance"
    )
    currency: Literal["INR"] = "INR"


class CurrencyConversionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    original_amount: Decimal
    converted_amount: Decimal
    from_currency: CurrencyCode
    to_currency: CurrencyCode
    rate: Decimal = Field(
        description="Target-currency units per one source-currency unit."
    )
    rate_as_of: str