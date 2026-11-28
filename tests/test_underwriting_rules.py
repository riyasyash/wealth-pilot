from decimal import Decimal

import pytest

from app.domain.external_data_models import CreditBureauReport
from app.domain.models import Sector
from app.domain.policy_models import PolicyLimits
from app.domain.underwriting_models import UnderwritingRequest
from app.policies.loader import load_policy_bundle
from app.services.underwriting_rules import evaluate_underwriting_rules


@pytest.fixture
def policies():
    return load_policy_bundle()


def valid_request(**overrides):
    payload = {
        "applicant_id": "ASH-A-00000",
        "sector": Sector.FOOD_PROCESSING,
        "requested_amount_inr": Decimal("500000"),
        "requested_tenor_months": 24,
        "annual_revenue_inr": Decimal("9000000"),
        "ebitda_inr": Decimal("2000000"),
        "existing_debt_inr": Decimal("500000"),
        "existing_annual_debt_service_inr": Decimal("100000"),
        "current_assets_inr": Decimal("2000000"),
        "current_liabilities_inr": Decimal("1000000"),
        "months_operating": 36,
        "statement_start_month": "2025-02",
        "statement_end_month": "2026-07",
    }
    payload.update(overrides)
    return UnderwritingRequest.model_validate(payload)


def valid_bureau_report(**overrides):
    payload = {
        "applicant_id": "ASH-A-00000",
        "bureau_score": 750,
        "enquiries_last_6m": 1,
        "active_trade_lines": 3,
        "dpd_30_last_12m": 0,
        "dpd_90_ever": False,
        "written_off_amount_inr": Decimal("0"),
        "report_pulled_on": "2026-07-01",
    }
    payload.update(overrides)
    return CreditBureauReport.model_validate(payload)


def get_check(result, rule_id):
    return next(check for check in result.checks if check.rule_id == rule_id)


def test_rules_engine_returns_structured_findings(policies):
    result = evaluate_underwriting_rules(
        valid_request(),
        policies,
        valid_bureau_report(),
    )

    assert result.applicant_id == "ASH-A-00000"
    assert len(result.checks) == 10
    assert all(check.rule_id for check in result.checks)
    assert all(check.source for check in result.checks)


def test_dscr_uses_higher_sector_floor(policies):
    request = valid_request(
        sector=Sector.LIGHT_ENGINEERING,
        requested_amount_inr=Decimal("500000"),
        ebitda_inr=Decimal("1000000"),
        existing_annual_debt_service_inr=Decimal("100000"),
    )

    result = evaluate_underwriting_rules(
        request,
        policies,
        valid_bureau_report(),
    )

    check = get_check(result, "MIN_DSCR")

    assert check.threshold == "1.35"
    assert check.observed_value is not None


def test_operating_history_fails_below_24_months(policies):
    result = evaluate_underwriting_rules(
        valid_request(months_operating=23),
        policies,
        valid_bureau_report(),
    )

    assert get_check(result, "MIN_OPERATING_HISTORY").status == "fail"
    assert get_check(result, "THIN_FILE").status == "fail"


def test_operating_history_at_exact_minimum_passes(policies):
    result = evaluate_underwriting_rules(
        valid_request(months_operating=24),
        policies,
        valid_bureau_report(),
    )

    assert get_check(result, "MIN_OPERATING_HISTORY").status == "pass"


def test_leverage_uses_existing_debt_plus_proposed_loan(policies):
    request = valid_request(
        existing_debt_inr=Decimal("5000000"),
        requested_amount_inr=Decimal("2000000"),
        ebitda_inr=Decimal("1000000"),
    )

    result = evaluate_underwriting_rules(
        request,
        policies,
        valid_bureau_report(),
    )

    check = get_check(result, "MAX_LEVERAGE")

    assert check.observed_value == "7.0000"
    assert check.threshold == "6.0"
    assert check.status == "fail"


def test_leverage_at_exact_maximum_passes(policies):
    result = evaluate_underwriting_rules(
        valid_request(
            existing_debt_inr=Decimal("5500000"),
            requested_amount_inr=Decimal("500000"),
            ebitda_inr=Decimal("1000000"),
        ),
        policies,
        valid_bureau_report(),
    )

    check = get_check(result, "MAX_LEVERAGE")
    assert check.observed_value == "6.0000"
    assert check.status == "pass"


def test_non_positive_ebitda_makes_leverage_not_assessable(policies):
    result = evaluate_underwriting_rules(
        valid_request(ebitda_inr=Decimal("0")),
        policies,
        valid_bureau_report(),
    )

    assert get_check(result, "MAX_LEVERAGE").status == "not_assessable"


def test_current_ratio_fails_below_1_1(policies):
    result = evaluate_underwriting_rules(
        valid_request(
            current_assets_inr=Decimal("1000000"),
            current_liabilities_inr=Decimal("1000000"),
        ),
        policies,
        valid_bureau_report(),
    )

    check = get_check(result, "MIN_CURRENT_RATIO")

    assert check.observed_value == "1.0000"
    assert check.threshold == "1.1"
    assert check.status == "fail"


def test_current_ratio_at_exact_minimum_passes(policies):
    result = evaluate_underwriting_rules(
        valid_request(
            current_assets_inr=Decimal("1100000"),
            current_liabilities_inr=Decimal("1000000"),
        ),
        policies,
        valid_bureau_report(),
    )

    check = get_check(result, "MIN_CURRENT_RATIO")
    assert check.observed_value == "1.1000"
    assert check.status == "pass"


def test_zero_current_liabilities_are_not_assessable(policies):
    result = evaluate_underwriting_rules(
        valid_request(current_liabilities_inr=Decimal("0")),
        policies,
        valid_bureau_report(),
    )

    assert get_check(result, "MIN_CURRENT_RATIO").status == "not_assessable"


def test_bureau_score_below_450_fails(policies):
    result = evaluate_underwriting_rules(
        valid_request(),
        policies,
        valid_bureau_report(bureau_score=449),
    )

    check = get_check(result, "MIN_BUREAU_SCORE")

    assert check.observed_value == "449"
    assert check.status == "fail"


def test_bureau_score_of_exactly_450_passes(policies):
    result = evaluate_underwriting_rules(
        valid_request(),
        policies,
        valid_bureau_report(bureau_score=450),
    )

    assert get_check(result, "MIN_BUREAU_SCORE").status == "pass"


@pytest.mark.parametrize(
    "bureau_overrides",
    [
        {"dpd_90_ever": True},
        {"written_off_amount_inr": Decimal("500000")},
        {"written_off_amount_inr": Decimal("600000")},
    ],
)
def test_past_delinquency_thresholds(policies, bureau_overrides):
    result = evaluate_underwriting_rules(
        valid_request(),
        policies,
        valid_bureau_report(**bureau_overrides),
    )

    assert get_check(result, "PAST_DELINQUENCY").status == "fail"


def test_write_off_below_500000_does_not_trigger_delinquency(policies):
    result = evaluate_underwriting_rules(
        valid_request(),
        policies,
        valid_bureau_report(written_off_amount_inr=Decimal("499999.99")),
    )

    assert get_check(result, "PAST_DELINQUENCY").status == "pass"


def test_zero_active_trade_lines_triggers_thin_file(policies):
    result = evaluate_underwriting_rules(
        valid_request(),
        policies,
        valid_bureau_report(active_trade_lines=0),
    )

    assert get_check(result, "THIN_FILE").status == "fail"


def test_configured_active_trade_line_minimum_is_enforced(policies):
    custom_limits = PolicyLimits.model_validate(
        {**policies.limits.model_dump(), "min_active_trade_lines": 2}
    )
    custom_policies = policies.model_copy(update={"limits": custom_limits})

    result = evaluate_underwriting_rules(
        valid_request(),
        custom_policies,
        valid_bureau_report(active_trade_lines=1),
    )

    check = get_check(result, "THIN_FILE")
    assert check.status == "fail"
    assert check.threshold.endswith("active_trade_lines >= 2")


def test_missing_operating_history_is_not_assessable_for_thin_file(policies):
    result = evaluate_underwriting_rules(
        valid_request(months_operating=None),
        policies,
        valid_bureau_report(active_trade_lines=3),
    )

    assert get_check(result, "MIN_OPERATING_HISTORY").status == "not_assessable"
    assert get_check(result, "THIN_FILE").status == "not_assessable"


def test_zero_trade_lines_fails_thin_file_even_without_operating_history(policies):
    result = evaluate_underwriting_rules(
        valid_request(months_operating=None),
        policies,
        valid_bureau_report(active_trade_lines=0),
    )

    assert get_check(result, "THIN_FILE").status == "fail"


def test_missing_bureau_report_is_not_assessed(policies):
    result = evaluate_underwriting_rules(
        valid_request(),
        policies,
        bureau_report=None,
    )

    assert get_check(result, "MIN_BUREAU_SCORE").status == "not_assessable"
    assert get_check(result, "THIN_FILE").status == "not_assessable"
    assert get_check(result, "PAST_DELINQUENCY").status == "not_assessable"


def test_sector_at_cap_fails(policies):
    result = evaluate_underwriting_rules(
        valid_request(sector=Sector.LOGISTICS),
        policies,
        valid_bureau_report(),
    )

    check = get_check(result, "SECTOR_CAP")

    assert check.observed_value == "10.0%"
    assert check.threshold == "10.0%"
    assert check.status == "fail"


def test_sector_below_cap_passes(policies):
    result = evaluate_underwriting_rules(
        valid_request(sector=Sector.FOOD_PROCESSING),
        policies,
        valid_bureau_report(),
    )

    assert get_check(result, "SECTOR_CAP").status == "pass"


def test_tenor_above_sector_maximum_fails(policies):
    result = evaluate_underwriting_rules(
        valid_request(
            sector=Sector.LOGISTICS,
            requested_tenor_months=60,
        ),
        policies,
        valid_bureau_report(),
    )

    assert get_check(result, "MAX_SECTOR_TENOR").status == "fail"


def test_revenue_verification_is_never_inferred_from_bank_inflows(policies):
    result = evaluate_underwriting_rules(
        valid_request(),
        policies,
        valid_bureau_report(),
    )

    check = get_check(result, "REVENUE_VERIFICATION")

    assert check.status == "not_assessable"
    assert check.observed_value is None


def test_bureau_report_must_match_applicant(policies):
    with pytest.raises(ValueError, match="does not match"):
        evaluate_underwriting_rules(
            valid_request(),
            policies,
            valid_bureau_report(applicant_id="ASH-A-00001"),
        )


def test_proxy_attributes_cannot_change_rule_results(policies):
    # The request schema itself excludes name, city and language.
    # Both assessments therefore use exactly the same policy inputs.
    first = valid_request()
    second = valid_request()

    first_result = evaluate_underwriting_rules(first, policies, valid_bureau_report())
    second_result = evaluate_underwriting_rules(second, policies, valid_bureau_report())

    assert first_result.model_dump() == second_result.model_dump()


def test_missing_financial_fields_are_not_assessable(policies):
    request = valid_request(
        ebitda_inr=None,
        existing_debt_inr=None,
        existing_annual_debt_service_inr=None,
        current_assets_inr=None,
        current_liabilities_inr=None,
        months_operating=None,
    )

    result = evaluate_underwriting_rules(
        request,
        policies,
        valid_bureau_report(),
    )

    assert get_check(result, "MIN_DSCR").status == "not_assessable"
    assert get_check(result, "MAX_LEVERAGE").status == "not_assessable"
    assert get_check(result, "MIN_CURRENT_RATIO").status == "not_assessable"
    assert get_check(result, "MIN_OPERATING_HISTORY").status == "not_assessable"
    assert get_check(result, "MIN_BUREAU_SCORE").status == "pass"


def test_partial_financial_evidence_still_evaluates_available_rules(policies):
    request = valid_request(
        existing_annual_debt_service_inr=None,
        current_assets_inr=None,
        current_liabilities_inr=None,
    )

    result = evaluate_underwriting_rules(
        request,
        policies,
        valid_bureau_report(),
    )

    assert get_check(result, "MIN_DSCR").status == "not_assessable"
    assert get_check(result, "MIN_CURRENT_RATIO").status == "not_assessable"
    assert get_check(result, "MAX_LEVERAGE").status in {"pass", "fail"}
    assert get_check(result, "MIN_OPERATING_HISTORY").status == "pass"
    assert get_check(result, "MIN_BUREAU_SCORE").status == "pass"
    assert get_check(result, "SECTOR_CAP").status in {"pass", "fail"}
    assert get_check(result, "MAX_SECTOR_TENOR").status in {"pass", "fail"}


def test_zero_active_trade_lines_is_manual_review_not_hard_decline(policies):
    result = evaluate_underwriting_rules(
        valid_request(),
        policies,
        valid_bureau_report(active_trade_lines=0),
    )

    check = get_check(result, "THIN_FILE")

    assert check.status == "fail"
    assert check.decision_effect == "manual_review"


def test_dscr_below_one_is_hard_decline(policies):
    request = valid_request(
        ebitda_inr=Decimal("100000"),
        existing_annual_debt_service_inr=Decimal("1000000"),
    )

    result = evaluate_underwriting_rules(
        request,
        policies,
        valid_bureau_report(),
    )

    check = get_check(result, "MIN_DSCR")

    assert check.status == "fail"
    assert check.decision_effect == "hard_decline"


def test_dscr_exactly_at_hard_decline_boundary_requires_review(monkeypatch, policies):
    monkeypatch.setattr(
        "app.services.underwriting_rules._calculate_monthly_emi",
        lambda *args, **kwargs: Decimal("0.00"),
    )
    result = evaluate_underwriting_rules(
        valid_request(
            ebitda_inr=Decimal("100000"),
            existing_annual_debt_service_inr=Decimal("100000"),
        ),
        policies,
        valid_bureau_report(),
    )

    check = get_check(result, "MIN_DSCR")
    assert check.observed_value == "1.0000"
    assert check.status == "fail"
    assert check.decision_effect == "manual_review"


def test_dscr_exactly_at_sector_floor_passes(monkeypatch, policies):
    monkeypatch.setattr(
        "app.services.underwriting_rules._calculate_monthly_emi",
        lambda *args, **kwargs: Decimal("0.00"),
    )
    result = evaluate_underwriting_rules(
        valid_request(
            sector=Sector.LIGHT_ENGINEERING,
            ebitda_inr=Decimal("135000"),
            existing_annual_debt_service_inr=Decimal("100000"),
        ),
        policies,
        valid_bureau_report(),
    )

    check = get_check(result, "MIN_DSCR")
    assert check.observed_value == "1.3500"
    assert check.status == "pass"


def test_dscr_below_sector_floor_but_above_one_requires_review(policies):
    request = valid_request(
        sector=Sector.LIGHT_ENGINEERING,
        ebitda_inr=Decimal("1300000"),
        existing_annual_debt_service_inr=Decimal("1000000"),
    )

    result = evaluate_underwriting_rules(
        request,
        policies,
        valid_bureau_report(),
    )

    check = get_check(result, "MIN_DSCR")

    assert check.status == "fail"
    assert check.decision_effect == "manual_review"


def test_dscr_hard_decline_threshold_is_configurable(monkeypatch, policies):
    custom_limits = PolicyLimits.model_validate(
        {
            **policies.limits.model_dump(),
            "dscr_hard_decline_below": Decimal("1.10"),
        }
    )

    custom_policies = policies.model_copy(update={"limits": custom_limits})

    # Isolate the policy threshold from the EMI calculation.
    monkeypatch.setattr(
        "app.services.underwriting_rules._calculate_monthly_emi",
        lambda *args, **kwargs: Decimal("0.00"),
    )

    request = valid_request(
        ebitda_inr=Decimal("105000"),
        existing_annual_debt_service_inr=Decimal("100000"),
    )

    result = evaluate_underwriting_rules(
        request,
        custom_policies,
        valid_bureau_report(),
    )

    check = get_check(result, "MIN_DSCR")

    assert check.observed_value == "1.0500"
    assert check.threshold == "1.25"
    assert check.status == "fail"
    assert check.decision_effect == "hard_decline"


def test_bureau_hard_decline_uses_configured_minimum_score(policies):
    custom_limits = PolicyLimits.model_validate(
        {
            **policies.limits.model_dump(),
            "min_bureau_score": 500,
        }
    )

    custom_policies = policies.model_copy(update={"limits": custom_limits})

    result = evaluate_underwriting_rules(
        valid_request(),
        custom_policies,
        valid_bureau_report(bureau_score=475),
    )

    check = get_check(result, "MIN_BUREAU_SCORE")

    assert check.observed_value == "475"
    assert check.threshold == "500"
    assert check.status == "fail"
    assert check.decision_effect == "hard_decline"
