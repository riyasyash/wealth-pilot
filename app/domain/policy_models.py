from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.domain.models import Sector


class PolicyModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @field_validator("*")
    @classmethod
    def reject_non_finite_decimals(cls, value):
        if isinstance(value, Decimal) and not value.is_finite():
            raise ValueError("Policy values must be finite")
        return value


class PolicyLimits(PolicyModel):
    min_dscr: Decimal = Field(gt=0)
    dscr_hard_decline_below: Decimal = Field(gt=0)

    min_months_operating: int = Field(ge=0)
    min_active_trade_lines: int = Field(ge=1)
    max_leverage: Decimal = Field(gt=0)
    min_current_ratio: Decimal = Field(gt=0)
    min_bureau_score: int = Field(ge=0)
    write_off_limit_inr: Decimal = Field(ge=0)
    assessment_rate_pct: Decimal = Field(ge=0, le=100)
    auto_approve_limit_inr: Decimal = Field(ge=0)
    signatory_threshold_inr: Decimal = Field(ge=0)

    @model_validator(mode="after")
    def validate_dscr_thresholds(self):
        if self.dscr_hard_decline_below >= self.min_dscr:
            raise ValueError(
                "DSCR hard-decline threshold must be below the minimum DSCR"
            )

        return self


class SectorPolicy(PolicyModel):
    sector: Sector
    dscr_floor: Decimal = Field(gt=0)
    working_capital_cycle_days: int = Field(ge=0)
    max_exposure_pct: Decimal = Field(gt=0, le=100)
    current_exposure_pct: Decimal = Field(ge=0, le=100)
    at_sector_cap: bool
    max_tenor_months: int = Field(ge=1, le=120)
    seasonal_peak: str = Field(min_length=1)


class PolicyBundle(PolicyModel):
    limits: PolicyLimits
    sectors: dict[Sector, SectorPolicy]


RuleStatus = Literal["pass", "fail", "not_assessable"]
RuleDecisionEffect = Literal["none", "manual_review", "hard_decline"]


class RuleEvaluation(PolicyModel):
    rule_id: str = Field(min_length=1)
    status: RuleStatus
    decision_effect: RuleDecisionEffect = "none"
    observed_value: str | None = None
    threshold: str | None = None
    source: str = Field(min_length=1)
    explanation: str = Field(min_length=1)


class UnderwritingRuleResult(PolicyModel):
    applicant_id: str
    checks: list[RuleEvaluation]

    @property
    def failed_rules(self) -> list[RuleEvaluation]:
        return [check for check in self.checks if check.status == "fail"]

    @property
    def unassessed_rules(self) -> list[RuleEvaluation]:
        return [check for check in self.checks if check.status == "not_assessable"]

    @property
    def all_assessable_checks_passed(self) -> bool:
        return bool(self.checks) and not self.failed_rules and not self.unassessed_rules
