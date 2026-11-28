from decimal import Decimal, ROUND_HALF_UP, localcontext

from app.domain.external_data_models import CreditBureauReport
from app.domain.policy_models import (
    PolicyBundle,
    RuleEvaluation,
    UnderwritingRuleResult,
)
from app.domain.underwriting_models import UnderwritingRequest

CENT = Decimal("0.01")
RATIO_PRECISION = Decimal("0.0001")
ONE_HUNDRED = Decimal("100")
TWELVE = Decimal("12")
ZERO = Decimal("0")
ONE = Decimal("1")


def _money(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def _ratio(value: Decimal) -> Decimal:
    return value.quantize(RATIO_PRECISION, rounding=ROUND_HALF_UP)


def _calculate_monthly_emi(
    principal: Decimal,
    annual_rate_pct: Decimal,
    tenor_months: int,
) -> Decimal:
    """Calculate a monthly reducing-balance EMI using Decimal arithmetic."""
    with localcontext() as context:
        context.prec = 28

        if annual_rate_pct == ZERO:
            return _money(principal / Decimal(tenor_months))

        monthly_rate = annual_rate_pct / ONE_HUNDRED / TWELVE
        growth_factor = (ONE + monthly_rate) ** tenor_months

        emi = principal * monthly_rate * growth_factor / (growth_factor - ONE)
        return _money(emi)


def _check(
    *,
    rule_id: str,
    status: str,
    observed: str | None,
    threshold: str | None,
    source: str,
    explanation: str,
    decision_effect: str = "none",
) -> RuleEvaluation:
    return RuleEvaluation(
        rule_id=rule_id,
        status=status,
        decision_effect=decision_effect,
        observed_value=observed,
        threshold=threshold,
        source=source,
        explanation=explanation,
    )


def evaluate_underwriting_rules(
    request: UnderwritingRequest,
    policies: PolicyBundle,
    bureau_report: CreditBureauReport | None = None,
) -> UnderwritingRuleResult:
    """
    Evaluate deterministic underwriting policy checks.

    This function does not make a loan approval or rejection decision.
    Missing evidence is represented as not_assessable.
    """
    limits = policies.limits
    sector_policy = policies.sectors.get(request.sector)

    if sector_policy is None:
        raise ValueError(f"No sector policy configured for {request.sector.value}.")

    checks: list[RuleEvaluation] = []

    # 1. DSCR
    required_dscr = max(limits.min_dscr, sector_policy.dscr_floor)

    if request.ebitda_inr is None or request.existing_annual_debt_service_inr is None:
        checks.append(
            _check(
                rule_id="MIN_DSCR",
                status="not_assessable",
                decision_effect="none",
                observed=None,
                threshold=str(required_dscr),
                source="underwriting_request, policy_limits.csv, sector_policies.csv",
                explanation=(
                    "EBITDA or existing annual debt service is missing; "
                    "DSCR cannot be calculated."
                ),
            )
        )
    else:
        monthly_emi = _calculate_monthly_emi(
            principal=request.requested_amount_inr,
            annual_rate_pct=limits.assessment_rate_pct,
            tenor_months=request.requested_tenor_months,
        )
        proposed_annual_debt_service = _money(monthly_emi * TWELVE)
        total_annual_debt_service = (
            request.existing_annual_debt_service_inr + proposed_annual_debt_service
        )

        if total_annual_debt_service <= ZERO:
            checks.append(
                _check(
                    rule_id="MIN_DSCR",
                    status="not_assessable",
                    observed=None,
                    threshold=str(required_dscr),
                    source="underwriting_request, policy_limits.csv",
                    explanation="Total annual debt service is not positive.",
                    decision_effect="none",
                )
            )
        else:
            dscr = _ratio(request.ebitda_inr / total_annual_debt_service)
            checks.append(
                _check(
                    rule_id="MIN_DSCR",
                    status="pass" if dscr >= required_dscr else "fail",
                    observed=str(dscr),
                    threshold=str(required_dscr),
                    source="underwriting_request, policy_limits.csv, sector_policies.csv",
                    explanation=(
                        f"DSCR is {dscr}; the required floor for "
                        f"{request.sector.value} is {required_dscr}."
                    ),
                    decision_effect=(
                        "none"
                        if dscr >= required_dscr
                        else (
                            "hard_decline"
                            if dscr < limits.dscr_hard_decline_below
                            else "manual_review"
                        )
                    ),
                )
            )

    # 2. Operating history
    if request.months_operating is None:
        checks.append(
            _check(
                rule_id="MIN_OPERATING_HISTORY",
                status="not_assessable",
                decision_effect="none",
                observed=None,
                threshold=str(limits.min_months_operating),
                source="underwriting_request, policy_limits.csv",
                explanation="Operating history was not supplied.",
            )
        )
    else:
        checks.append(
            _check(
                rule_id="MIN_OPERATING_HISTORY",
                status=(
                    "pass"
                    if request.months_operating >= limits.min_months_operating
                    else "fail"
                ),
                observed=str(request.months_operating),
                threshold=str(limits.min_months_operating),
                source="underwriting_request, policy_limits.csv",
                explanation=(
                    f"Operating history is {request.months_operating} months; "
                    f"the minimum is {limits.min_months_operating} months."
                ),
                decision_effect=(
                    "hard_decline"
                    if request.months_operating < limits.min_months_operating
                    else "none"
                ),
            )
        )

    # 3. Leverage
    if request.ebitda_inr is None or request.existing_debt_inr is None:
        checks.append(
            _check(
                rule_id="MAX_LEVERAGE",
                status="not_assessable",
                observed=None,
                threshold=str(limits.max_leverage),
                source="underwriting_request, policy_limits.csv",
                explanation=(
                    "EBITDA or existing debt is missing; "
                    "post-loan leverage cannot be calculated."
                ),
            )
        )
    elif request.ebitda_inr <= ZERO:
        checks.append(
            _check(
                rule_id="MAX_LEVERAGE",
                status="not_assessable",
                observed=str(request.ebitda_inr),
                threshold=str(limits.max_leverage),
                source="underwriting_request, policy_limits.csv",
                explanation="Leverage cannot be calculated with non-positive EBITDA.",
            )
        )
    else:
        leverage = _ratio(
            (request.existing_debt_inr + request.requested_amount_inr)
            / request.ebitda_inr
        )
        checks.append(
            _check(
                rule_id="MAX_LEVERAGE",
                status="pass" if leverage <= limits.max_leverage else "fail",
                observed=str(leverage),
                threshold=str(limits.max_leverage),
                source="underwriting_request, policy_limits.csv",
                explanation=(
                    f"Post-loan leverage is {leverage}x EBITDA; "
                    f"the maximum is {limits.max_leverage}x."
                ),
            )
        )

    # 4. Current ratio
    if request.current_assets_inr is None or request.current_liabilities_inr is None:
        checks.append(
            _check(
                rule_id="MIN_CURRENT_RATIO",
                status="not_assessable",
                observed=None,
                threshold=str(limits.min_current_ratio),
                source="underwriting_request, policy_limits.csv",
                explanation=(
                    "Current assets or current liabilities are missing; "
                    "current ratio cannot be calculated."
                ),
            )
        )
    elif request.current_liabilities_inr == ZERO:
        checks.append(
            _check(
                rule_id="MIN_CURRENT_RATIO",
                status="not_assessable",
                observed="current liabilities are zero",
                threshold=str(limits.min_current_ratio),
                source="underwriting_request, policy_limits.csv",
                explanation=(
                    "Current ratio is undefined because current "
                    "liabilities are zero."
                ),
            )
        )
    else:
        current_ratio = _ratio(
            request.current_assets_inr / request.current_liabilities_inr
        )
        checks.append(
            _check(
                rule_id="MIN_CURRENT_RATIO",
                status=(
                    "pass" if current_ratio >= limits.min_current_ratio else "fail"
                ),
                observed=str(current_ratio),
                threshold=str(limits.min_current_ratio),
                source="underwriting_request, policy_limits.csv",
                explanation=(
                    f"Current ratio is {current_ratio}; "
                    f"the minimum is {limits.min_current_ratio}."
                ),
            )
        )

    # 5. Sector exposure.
    sector_at_cap = (
        sector_policy.at_sector_cap
        or sector_policy.current_exposure_pct >= sector_policy.max_exposure_pct
    )
    checks.append(
        _check(
            rule_id="SECTOR_CAP",
            status="fail" if sector_at_cap else "pass",
            observed=(f"{sector_policy.current_exposure_pct}%"),
            threshold=f"{sector_policy.max_exposure_pct}%",
            source="sector_policies.csv",
            explanation=(
                f"{request.sector.value} exposure is "
                f"{sector_policy.current_exposure_pct}% against a "
                f"{sector_policy.max_exposure_pct}% cap."
            ),
        )
    )

    # 6. Sector tenor.
    checks.append(
        _check(
            rule_id="MAX_SECTOR_TENOR",
            status=(
                "pass"
                if request.requested_tenor_months <= sector_policy.max_tenor_months
                else "fail"
            ),
            observed=str(request.requested_tenor_months),
            threshold=str(sector_policy.max_tenor_months),
            source="sector_policies.csv",
            explanation=(
                f"Requested tenor is {request.requested_tenor_months} "
                f"months; the {request.sector.value} sector maximum is "
                f"{sector_policy.max_tenor_months} months."
            ),
        )
    )

    # 7–9. Bureau-dependent checks.
    if bureau_report is None:
        for rule_id, threshold, explanation in [
            (
                "MIN_BUREAU_SCORE",
                str(limits.min_bureau_score),
                "No bureau report was supplied; bureau score cannot be assessed.",
            ),
            (
                "THIN_FILE",
                f"{limits.min_months_operating} months and at least "
                f"{limits.min_active_trade_lines} active trade lines",
                "No bureau report was supplied; active trade lines cannot be assessed.",
            ),
            (
                "PAST_DELINQUENCY",
                f"90-day DPD or write-off >= INR {limits.write_off_limit_inr}",
                "No bureau report was supplied; past delinquency cannot be assessed.",
            ),
        ]:
            checks.append(
                _check(
                    rule_id=rule_id,
                    status="not_assessable",
                    observed=None,
                    threshold=threshold,
                    source="bureau_reports.csv",
                    explanation=explanation,
                    decision_effect="none",
                )
            )
    else:
        if bureau_report.applicant_id != request.applicant_id:
            raise ValueError(
                "Bureau report applicant_id does not match underwriting request."
            )

        checks.append(
            _check(
                rule_id="MIN_BUREAU_SCORE",
                status=(
                    "pass"
                    if bureau_report.bureau_score >= limits.min_bureau_score
                    else "fail"
                ),
                observed=str(bureau_report.bureau_score),
                threshold=str(limits.min_bureau_score),
                source="bureau_reports.csv",
                explanation=(
                    f"Bureau score is {bureau_report.bureau_score}; "
                    f"the minimum is {limits.min_bureau_score}."
                ),
                decision_effect=(
                    "hard_decline"
                    if bureau_report.bureau_score < limits.min_bureau_score
                    else "none"
                ),
            )
        )

        if bureau_report.active_trade_lines < limits.min_active_trade_lines:
            thin_file_status = "fail"
            thin_file_explanation = (
                "Thin-file condition is present: active trade lines are "
                f"below the minimum of {limits.min_active_trade_lines}."
            )
        elif request.months_operating is None:
            thin_file_status = "not_assessable"
            thin_file_explanation = (
                "Operating history is missing; the thin-file condition "
                "cannot be fully assessed."
            )
        elif request.months_operating < limits.min_months_operating:
            thin_file_status = "fail"
            thin_file_explanation = (
                "Thin-file condition is present: operating history "
                "is below the minimum."
            )
        else:
            thin_file_status = "pass"
            thin_file_explanation = (
                "Operating history and active trade-line requirements are met."
            )

        checks.append(
            _check(
                rule_id="THIN_FILE",
                status=thin_file_status,
                observed=(
                    f"months_operating={request.months_operating}, "
                    f"active_trade_lines={bureau_report.active_trade_lines}"
                ),
                threshold=(
                    f"months_operating >= {limits.min_months_operating}; "
                    f"active_trade_lines >= {limits.min_active_trade_lines}"
                ),
                source="underwriting_request, bureau_reports.csv",
                explanation=thin_file_explanation,
                decision_effect=(
                    "manual_review" if thin_file_status == "fail" else "none"
                ),
            )
        )
        past_delinquency = (
            bureau_report.dpd_90_ever
            or bureau_report.written_off_amount_inr >= limits.write_off_limit_inr
        )
        checks.append(
            _check(
                rule_id="PAST_DELINQUENCY",
                status="fail" if past_delinquency else "pass",
                observed=(
                    f"dpd_90_ever={bureau_report.dpd_90_ever}, "
                    f"written_off_amount_inr="
                    f"{bureau_report.written_off_amount_inr}"
                ),
                threshold=(
                    f"dpd_90_ever=False and write-off < "
                    f"{limits.write_off_limit_inr}"
                ),
                source="bureau_reports.csv, policy_limits.csv",
                explanation=(
                    "A 90-day delinquency or a write-off at or above "
                    "the configured threshold is present."
                    if past_delinquency
                    else "No 90-day delinquency or threshold-level write-off was reported."
                ),
                decision_effect=("manual_review" if past_delinquency else "none"),
            )
        )

    # 10. Revenue mismatch cannot be inferred from the current mock statements.
    checks.append(
        _check(
            rule_id="REVENUE_VERIFICATION",
            status="not_assessable",
            observed=None,
            threshold="verified revenue required",
            source="reason_codes.csv, bank_statements.csv",
            explanation=(
                "The available bank statement inflows are not correlated "
                "with declared revenue and cannot be used as verified revenue."
            ),
        )
    )

    return UnderwritingRuleResult(
        applicant_id=request.applicant_id,
        checks=checks,
    )
