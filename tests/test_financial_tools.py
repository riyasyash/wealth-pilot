from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.domain.financial_models import (
    CalculateDSCRInput,
    CalculateLoanInterestInput,
    ConvertCurrencyInput,
)
from app.tools import financial
from app.tools.financial import (
    FinancialToolError,
    calculate_dscr,
    calculate_loan_interest,
    convert_currency,
)


def test_calculate_dscr_uses_configured_assessment_rate():
    result = calculate_dscr(
        CalculateDSCRInput(
            ebitda_inr=Decimal("1286492"),
            existing_annual_debt_service_inr=Decimal("296000"),
            proposed_loan_amount_inr=Decimal("900000"),
            tenor_months=36,
        )
    )

    assert result.assessment_rate_pct == Decimal("14.0")
    assert result.monthly_emi_inr == Decimal("30759.87")
    assert result.proposed_annual_debt_service_inr == Decimal("369118.44")
    assert result.total_annual_debt_service_inr == Decimal("665118.44")
    assert result.dscr == Decimal("1.9342")


def test_calculate_dscr_uses_policy_bundle_not_currency_reference_rates(monkeypatch, tmp_path):
    rates_file = tmp_path / "reference_rates.csv"
    rates_file.write_text(
        "rate,value,as_of\\nUSD_INR,83.5,2026-08-01\\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(financial, "DEFAULT_REFERENCE_RATES_PATH", rates_file)

    result = calculate_dscr(
        CalculateDSCRInput(
            ebitda_inr=Decimal("1286492"),
            existing_annual_debt_service_inr=Decimal("296000"),
            proposed_loan_amount_inr=Decimal("900000"),
            tenor_months=36,
        )
    )

    assert result.assessment_rate_pct == Decimal("14.0")


def test_calculate_dscr_allows_negative_ebitda():
    result = calculate_dscr(
        CalculateDSCRInput(
            ebitda_inr=Decimal("-100000"),
            existing_annual_debt_service_inr=Decimal("50000"),
            proposed_loan_amount_inr=Decimal("100000"),
            tenor_months=12,
        )
    )

    assert result.dscr < 0


def test_calculate_loan_interest_returns_reducing_balance_summary():
    result = calculate_loan_interest(
        CalculateLoanInterestInput(
            principal_inr=Decimal("500000"),
            annual_interest_rate_pct=Decimal("12"),
            tenor_months=12,
        )
    )

    assert result.monthly_emi_inr == Decimal("44424.39")
    assert result.total_repayment_inr == Decimal("533092.68")
    assert result.total_interest_inr == Decimal("33092.68")
    assert result.repayment_method == "monthly_reducing_balance"


def test_calculate_loan_interest_supports_zero_interest():
    result = calculate_loan_interest(
        CalculateLoanInterestInput(
            principal_inr=Decimal("100000"),
            annual_interest_rate_pct=Decimal("0"),
            tenor_months=10,
        )
    )

    assert result.monthly_emi_inr == Decimal("10000.00")
    assert result.total_repayment_inr == Decimal("100000.00")
    assert result.total_interest_inr == Decimal("0.00")


def test_convert_currency_usd_to_inr():
    result = convert_currency(
        ConvertCurrencyInput(
            amount=Decimal("100"),
            from_currency="USD",
            to_currency="INR",
        )
    )

    assert result.converted_amount == Decimal("8350.00")
    assert result.rate == Decimal("83.5")
    assert result.rate_as_of == "2026-08-01"


def test_convert_currency_cross_rate():
    result = convert_currency(
        ConvertCurrencyInput(
            amount=Decimal("100"),
            from_currency="USD",
            to_currency="EUR",
        )
    )

    assert result.converted_amount == Decimal("92.57")
    assert result.rate_as_of == "2026-08-01"


def test_convert_currency_same_currency():
    result = convert_currency(
        ConvertCurrencyInput(
            amount=Decimal("123.45"),
            from_currency="INR",
            to_currency="INR",
        )
    )

    assert result.converted_amount == Decimal("123.45")
    assert result.rate == Decimal("1")


@pytest.mark.parametrize(
    "payload",
    [
        {
            "ebitda_inr": "100000",
            "existing_annual_debt_service_inr": "-1",
            "proposed_loan_amount_inr": "500000",
            "tenor_months": 36,
        },
        {
            "ebitda_inr": "100000",
            "existing_annual_debt_service_inr": "10000",
            "proposed_loan_amount_inr": "0",
            "tenor_months": 36,
        },
        {
            "ebitda_inr": "100000",
            "existing_annual_debt_service_inr": "10000",
            "proposed_loan_amount_inr": "500000",
            "tenor_months": 121,
        },
        {
            "ebitda_inr": "100000",
            "existing_annual_debt_service_inr": "10000",
            "proposed_loan_amount_inr": "500000",
            "tenor_months": 36,
            "city": "Chennai",
        },
    ],
)
def test_dscr_input_rejects_invalid_values_and_extra_fields(payload):
    with pytest.raises(ValidationError):
        CalculateDSCRInput.model_validate(payload)


@pytest.mark.parametrize(
    "rate, tenor",
    [
        (Decimal("-0.01"), 12),
        (Decimal("100.01"), 12),
        (Decimal("12"), 0),
        (Decimal("12"), 121),
    ],
)
def test_interest_input_rejects_invalid_rate_or_tenor(rate, tenor):
    with pytest.raises(ValidationError):
        CalculateLoanInterestInput(
            principal_inr=Decimal("100000"),
            annual_interest_rate_pct=rate,
            tenor_months=tenor,
        )


def test_currency_input_rejects_unsupported_currency():
    with pytest.raises(ValidationError):
        ConvertCurrencyInput(
            amount=Decimal("100"),
            from_currency="USD",
            to_currency="JPY",
        )


def test_currency_input_rejects_negative_amount():
    with pytest.raises(ValidationError):
        ConvertCurrencyInput(
            amount=Decimal("-1"),
            from_currency="USD",
            to_currency="INR",
        )


def test_missing_reference_data_returns_structured_error(monkeypatch, tmp_path):
    missing_file = tmp_path / "missing_reference_rates.csv"
    monkeypatch.setattr(
        financial,
        "DEFAULT_REFERENCE_RATES_PATH",
        missing_file,
    )

    with pytest.raises(FinancialToolError) as exc_info:
        convert_currency(
            ConvertCurrencyInput(
                amount=Decimal("100"),
                from_currency="USD",
                to_currency="INR",
            )
        )

    assert exc_info.value.to_dict() == {
        "error": True,
        "code": "REFERENCE_DATA_UNAVAILABLE",
        "message": "The financial reference-rate dataset is unavailable.",
    }


def test_inconsistent_reference_rate_dates_are_rejected(tmp_path):
    rates_file = tmp_path / "reference_rates.csv"
    rates_file.write_text(
        "rate,value,as_of\n"
        "assessment_rate_pct,14.0,2026-08-01\n"
        "USD_INR,83.5,2026-08-02\n",
        encoding="utf-8",
    )

    with pytest.raises(FinancialToolError) as exc_info:
        financial._load_reference_rates(rates_file)

    assert exc_info.value.code == "INCONSISTENT_REFERENCE_DATES"
