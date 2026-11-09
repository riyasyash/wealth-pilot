from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

EvidenceSufficiencyStatus = Literal[
    "sufficient",
    "limited",
    "insufficient",
]

StatementCoverageStatus = Literal[
    "complete",
    "partial",
    "no_data",
    "unavailable",
]


class EvidenceSufficiency(BaseModel):
    """Application-generated assessment of underwriting source completeness."""

    model_config = ConfigDict(extra="forbid")

    status: EvidenceSufficiencyStatus

    bureau_report_available: bool
    bank_statement_coverage_status: StatementCoverageStatus

    requested_month_count: int | None = Field(default=None, ge=0)
    available_month_count: int | None = Field(default=None, ge=0)
    coverage_pct: Decimal | None = Field(default=None, ge=0, le=100)

    duplicate_months: list[str] = Field(default_factory=list)
    missing_sources: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    @field_validator("coverage_pct")
    @classmethod
    def validate_finite_coverage(cls, value):
        if value is not None and not value.is_finite():
            raise ValueError("Coverage percentage must be finite")
        return value
