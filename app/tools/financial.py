import csv
import logging
from decimal import Decimal, ROUND_HALF_UP, localcontext
from pathlib import Path

from app.domain.financial_models import (
    CalculateDSCRInput,
    CalculateLoanInterestInput,
    ConvertCurrencyInput,
    CurrencyConversionResult,
    DSCRResult,
    LoanInterestResult,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REFERENCE_RATES_PATH = (
    PROJECT_ROOT / "data" / "wealthpilot" / "mock_api" / "reference_rates.csv"
)

CENT = Decimal("0.01")
DSCR_PRECISION = Decimal("0.0001")
TWELVE = Decimal("12")
ONE_HUNDRED = Decimal("100")


class FinancialToolError(Exception):
    """Expected, structured failure raised by a financial tool."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message

    def to_dict(self) -> dict[str, str]:
        return {
            "error": True,
            "code": self.code,
            "message": self.message,
        }


def _money(value: Decimal) -> Decimal:
    """Round an INR monetary value to two decimal places."""
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def _ratio(value: Decimal) -> Decimal:
    """Round a financial ratio to four decimal places."""
    return value.quantize(DSCR_PRECISION, rounding=ROUND_HALF_UP)


def _calculate_monthly_emi(
    principal: Decimal,
    annual_interest_rate_pct: Decimal,
    tenor_months: int,
) -> Decimal:
    """
    Calculate a fixed monthly EMI for a reducing-balance loan.

    The annual nominal rate is divided by 12. The result is rounded to
    paise before it is used to calculate total annual debt service.
    """
    if principal <= 0:
        raise FinancialToolError(
            "INVALID_PRINCIPAL",
            "Principal must be greater than zero.",
        )

    if annual_interest_rate_pct < 0 or annual_interest_rate_pct > 100:
        raise FinancialToolError(
            "INVALID_INTEREST_RATE",
            "Annual interest rate must be between 0 and 100 percent.",
        )

    if tenor_months < 1 or tenor_months > 120:
        raise FinancialToolError(
            "INVALID_TENOR",
            "Tenor must be between 1 and 120 months.",
        )

    with localcontext() as context:
        context.prec = 28

        if annual_interest_rate_pct == 0:
            return _money(principal / Decimal(tenor_months))

        monthly_rate = annual_interest_rate_pct / ONE_HUNDRED / TWELVE
        growth_factor = (Decimal("1") + monthly_rate) ** tenor_months

        emi = principal * monthly_rate * growth_factor / (growth_factor - Decimal("1"))

        return _money(emi)


def _load_reference_rates(
    path: Path | None = None,
) -> tuple[dict[str, Decimal], str]:
    if path is None:
        path = DEFAULT_REFERENCE_RATES_PATH
    if not path.is_file():
        raise FinancialToolError(
            "REFERENCE_DATA_UNAVAILABLE",
            "The financial reference-rate dataset is unavailable.",
        )

    rates: dict[str, Decimal] = {}
    as_of_dates: set[str] = set()

    try:
        with path.open("r", encoding="utf-8", newline="") as csv_file:
            reader = csv.DictReader(csv_file)

            required_columns = {"rate", "value", "as_of"}
            if not required_columns.issubset(reader.fieldnames or set()):
                raise FinancialToolError(
                    "INVALID_REFERENCE_DATA",
                    "The reference-rate dataset has an invalid schema.",
                )

            for row in reader:
                name = (row.get("rate") or "").strip()
                raw_value = (row.get("value") or "").strip()
                as_of = (row.get("as_of") or "").strip()

                if not name or not raw_value or not as_of:
                    raise FinancialToolError(
                        "INVALID_REFERENCE_DATA",
                        "The reference-rate dataset contains an incomplete row.",
                    )

                value = Decimal(raw_value)

                if not value.is_finite() or value <= 0:
                    raise FinancialToolError(
                        "INVALID_REFERENCE_DATA",
                        f"Reference rate '{name}' must be finite and positive.",
                    )

                rates[name] = value
                as_of_dates.add(as_of)

    except FinancialToolError:
        raise
    except (OSError, csv.Error, ValueError, ArithmeticError) as exc:
        logger.warning(
            "Unable to read financial reference data: error_type=%s",
            type(exc).__name__,
        )
        raise FinancialToolError(
            "INVALID_REFERENCE_DATA",
            "The financial reference-rate dataset could not be read.",
        ) from exc

    if len(as_of_dates) != 1:
        raise FinancialToolError(
            "INCONSISTENT_REFERENCE_DATES",
            "Reference rates must share one consistent as-of date.",
        )

    as_of = next(iter(as_of_dates))

    try:
        # Validate that the as-of value is an ISO date.
        from datetime import date

        date.fromisoformat(as_of)
    except ValueError as exc:
        raise FinancialToolError(
            "INVALID_REFERENCE_DATA",
            "The reference-rate as-of date is invalid.",
        ) from exc

    if "assessment_rate_pct" not in rates:
        raise FinancialToolError(
            "MISSING_ASSESSMENT_RATE",
            "The configured assessment interest rate is missing.",
        )

    return rates, as_of


def calculate_dscr(args: CalculateDSCRInput) -> DSCRResult:
    """
    Calculate DSCR using the configured assessment interest rate.

    Use this tool when assessing whether annual EBITDA can cover existing
    annual debt service plus repayments on a proposed loan. Do not use it
    when required financial inputs are unavailable; obtain those inputs first.

    Returns the configured assessment rate, monthly EMI, proposed annual
    debt service, total annual debt service and DSCR.
    """
    rates, _ = _load_reference_rates()
    assessment_rate = rates["assessment_rate_pct"]

    monthly_emi = _calculate_monthly_emi(
        principal=args.proposed_loan_amount_inr,
        annual_interest_rate_pct=assessment_rate,
        tenor_months=args.tenor_months,
    )

    proposed_annual_debt_service = _money(monthly_emi * TWELVE)

    total_annual_debt_service = (
        args.existing_annual_debt_service_inr + proposed_annual_debt_service
    )

    if total_annual_debt_service <= 0:
        raise FinancialToolError(
            "INVALID_DEBT_SERVICE",
            "Total annual debt service must be greater than zero.",
        )

    dscr = _ratio(args.ebitda_inr / total_annual_debt_service)

    return DSCRResult(
        ebitda_inr=args.ebitda_inr,
        existing_annual_debt_service_inr=(args.existing_annual_debt_service_inr),
        proposed_loan_amount_inr=args.proposed_loan_amount_inr,
        tenor_months=args.tenor_months,
        assessment_rate_pct=assessment_rate,
        monthly_emi_inr=monthly_emi,
        proposed_annual_debt_service_inr=proposed_annual_debt_service,
        total_annual_debt_service_inr=total_annual_debt_service,
        dscr=dscr,
    )


def calculate_loan_interest(
    args: CalculateLoanInterestInput,
) -> LoanInterestResult:
    """
    Calculate repayment and interest for a monthly reducing-balance loan.

    Use this tool to calculate the EMI, total scheduled repayments and
    total interest for a principal, annual interest rate and tenor.
    The annual nominal interest rate is divided by 12; repayments are
    assumed to occur monthly. This is not a flat-rate interest calculation.

    Returns INR amounts rounded to two decimal places.
    """
    monthly_emi = _calculate_monthly_emi(
        principal=args.principal_inr,
        annual_interest_rate_pct=args.annual_interest_rate_pct,
        tenor_months=args.tenor_months,
    )

    total_repayment = _money(monthly_emi * Decimal(args.tenor_months))
    total_interest = _money(total_repayment - args.principal_inr)

    return LoanInterestResult(
        principal_inr=args.principal_inr,
        annual_interest_rate_pct=args.annual_interest_rate_pct,
        tenor_months=args.tenor_months,
        monthly_emi_inr=monthly_emi,
        total_repayment_inr=total_repayment,
        total_interest_inr=total_interest,
    )


def convert_currency(
    args: ConvertCurrencyInput,
) -> CurrencyConversionResult:
    """
    Convert a monetary amount using the configured INR reference rates.

    Use this tool for INR, USD, EUR, GBP, AED and SGD conversions.
    Rates are read from reference_rates.csv and are expressed as INR
    per one unit of foreign currency. Cross-currency conversions are
    calculated through INR. Do not use for unsupported currencies or
    treat the reference rate as a live market quote.

    Returns the converted amount, applied cross-rate and rate as-of date.
    """
    rates, as_of = _load_reference_rates()

    def inr_per_unit(currency: str) -> Decimal:
        if currency == "INR":
            return Decimal("1")

        key = f"{currency}_INR"
        if key not in rates:
            raise FinancialToolError(
                "UNSUPPORTED_CURRENCY",
                f"No configured reference rate exists for {currency}.",
            )

        return rates[key]

    source_rate = inr_per_unit(args.from_currency)
    target_rate = inr_per_unit(args.to_currency)

    # INR per source unit divided by INR per target unit gives
    # target-currency units per source-currency unit.
    applied_rate = source_rate / target_rate
    converted_amount = _money(args.amount * applied_rate)

    return CurrencyConversionResult(
        original_amount=args.amount,
        converted_amount=converted_amount,
        from_currency=args.from_currency,
        to_currency=args.to_currency,
        rate=applied_rate,
        rate_as_of=as_of,
    )
