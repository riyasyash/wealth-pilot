import csv
import logging
from collections import Counter
from datetime import date, datetime
from decimal import Decimal, ROUND_HALF_UP, InvalidOperation
from pathlib import Path

from pydantic import ValidationError

from app.domain.external_data_models import (
    ApplicantProfile,
    ApplicantProfileLookupInput,
    BankStatementAnalysis,
    BankStatementLookupInput,
    BankStatementRecord,
    CreditBureauLookupInput,
    CreditBureauReport,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MOCK_API_DIR = PROJECT_ROOT / "data" / "wealthpilot" / "mock_api"

DEFAULT_APPLICANTS_PATH = MOCK_API_DIR / "applicants.csv"
DEFAULT_BUREAU_REPORTS_PATH = MOCK_API_DIR / "bureau_reports.csv"
DEFAULT_BANK_STATEMENTS_PATH = MOCK_API_DIR / "bank_statements.csv"

PERCENT_PRECISION = Decimal("0.01")


class ExternalDataToolError(Exception):
    """Expected, structured error from a mock external data provider."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message

    def to_dict(self) -> dict:
        return {
            "error": True,
            "code": self.code,
            "message": self.message,
        }


BANK_DATA_QUALITY_NOTES = [
    (
        "Statement coverage is incomplete and may be non-contiguous. "
        "Use missing_months and coverage_pct when interpreting the evidence."
    ),
    (
        "Multiple statement rows may exist for one applicant-month. "
        "Rows are returned separately and are not automatically summed."
    ),
    (
        "Mock bank inflows are not correlated with declared revenue. "
        "Do not treat them as verified revenue."
    ),
]


def _read_csv(
    path: Path,
    *,
    dataset_name: str,
    required_columns: set[str],
) -> list[dict[str, str]]:
    """Read and validate the structural schema of a CSV dataset."""

    if not path.is_file():
        raise ExternalDataToolError(
            "DATA_SOURCE_UNAVAILABLE",
            f"The {dataset_name} dataset is unavailable.",
        )

    try:
        with path.open("r", encoding="utf-8", newline="") as csv_file:
            reader = csv.DictReader(csv_file)

            actual_columns = set(reader.fieldnames or [])
            if not required_columns.issubset(actual_columns):
                raise ExternalDataToolError(
                    "INVALID_DATA_SOURCE",
                    f"The {dataset_name} dataset has an invalid schema.",
                )

            return list(reader)

    except ExternalDataToolError:
        raise
    except (OSError, csv.Error, UnicodeError) as exc:
        logger.warning(
            "Unable to read mock data source: dataset=%s error_type=%s",
            dataset_name,
            type(exc).__name__,
        )
        raise ExternalDataToolError(
            "INVALID_DATA_SOURCE",
            f"The {dataset_name} dataset could not be read.",
        ) from exc


def _parse_decimal(
    raw_value: str | None,
    *,
    field_name: str,
) -> Decimal:
    if raw_value is None or not raw_value.strip():
        raise ExternalDataToolError(
            "INVALID_DATA_SOURCE",
            f"Missing value for {field_name}.",
        )

    try:
        value = Decimal(raw_value.strip())
    except InvalidOperation as exc:
        raise ExternalDataToolError(
            "INVALID_DATA_SOURCE",
            f"Invalid numeric value for {field_name}.",
        ) from exc

    if not value.is_finite():
        raise ExternalDataToolError(
            "INVALID_DATA_SOURCE",
            f"Non-finite numeric value for {field_name}.",
        )

    return value


def _parse_int(
    raw_value: str | None,
    *,
    field_name: str,
) -> int:
    if raw_value is None or not raw_value.strip():
        raise ExternalDataToolError(
            "INVALID_DATA_SOURCE",
            f"Missing value for {field_name}.",
        )

    try:
        return int(raw_value.strip())
    except ValueError as exc:
        raise ExternalDataToolError(
            "INVALID_DATA_SOURCE",
            f"Invalid integer value for {field_name}.",
        ) from exc


def _parse_bool(
    raw_value: str | None,
    *,
    field_name: str,
) -> bool:
    if raw_value is None:
        raise ExternalDataToolError(
            "INVALID_DATA_SOURCE",
            f"Missing value for {field_name}.",
        )

    normalized = raw_value.strip().lower()

    if normalized == "true":
        return True
    if normalized == "false":
        return False

    raise ExternalDataToolError(
        "INVALID_DATA_SOURCE",
        f"Invalid boolean value for {field_name}.",
    )


def _parse_iso_date(
    raw_value: str | None,
    *,
    field_name: str,
) -> date:
    if raw_value is None or not raw_value.strip():
        raise ExternalDataToolError(
            "INVALID_DATA_SOURCE",
            f"Missing value for {field_name}.",
        )

    try:
        return date.fromisoformat(raw_value.strip())
    except ValueError as exc:
        raise ExternalDataToolError(
            "INVALID_DATA_SOURCE",
            f"Invalid ISO date value for {field_name}.",
        ) from exc


def _validate_output(model_class, payload: dict):
    try:
        return model_class.model_validate(payload)
    except ValidationError as exc:
        logger.warning(
            "Mock data failed output validation: model=%s",
            model_class.__name__,
        )
        raise ExternalDataToolError(
            "INVALID_DATA_SOURCE",
            f"The mock data failed {model_class.__name__} validation.",
        ) from exc


def get_applicant_profile(
    args: ApplicantProfileLookupInput,
    *,
    dataset_path: Path | None = None,
) -> ApplicantProfile:
    """
    Retrieve the trusted financial profile for one applicant.

    Only fields present in the applicant registry are returned.
    Missing financial fields are never inferred.
    """

    profile_path = dataset_path or DEFAULT_APPLICANTS_PATH

    rows = _read_csv(
        profile_path,
        dataset_name="applicants",
        required_columns={
            "applicant_id",
            "business_name",
            "sector",
            "annual_revenue_inr",
            "ebitda_inr",
            "existing_debt_inr",
            "months_operating",
        },
    )

    matches = [row for row in rows if row.get("applicant_id") == args.applicant_id]

    if not matches:
        raise ExternalDataToolError(
            "APPLICANT_NOT_FOUND",
            "No applicant profile exists for this identifier.",
        )

    if len(matches) > 1:
        raise ExternalDataToolError(
            "DUPLICATE_APPLICANT",
            "Multiple applicant profiles exist for this identifier.",
        )

    row = matches[0]

    payload = {
        "applicant_id": args.applicant_id,
        "business_name": (row.get("business_name") or "").strip(),
        "sector": (row.get("sector") or "").strip(),
        "annual_revenue_inr": _parse_decimal(
            row.get("annual_revenue_inr"),
            field_name="annual_revenue_inr",
        ),
        "ebitda_inr": _parse_decimal(
            row.get("ebitda_inr"),
            field_name="ebitda_inr",
        ),
        "existing_debt_inr": _parse_decimal(
            row.get("existing_debt_inr"),
            field_name="existing_debt_inr",
        ),
        "months_operating": _parse_int(
            row.get("months_operating"),
            field_name="months_operating",
        ),
    }

    return _validate_output(ApplicantProfile, payload)


def get_credit_bureau_report(
    args: CreditBureauLookupInput,
    *,
    dataset_path: Path | None = None,
    provider_id: str = "primary",
) -> CreditBureauReport:
    """
    Retrieve raw bureau attributes from a specified mock provider.

    This function performs no retries or failover. Those responsibilities
    belong to the credit-bureau reliability service.
    """

    report_path = dataset_path or DEFAULT_BUREAU_REPORTS_PATH

    rows = _read_csv(
        report_path,
        dataset_name=f"credit-bureau-{provider_id}",
        required_columns={
            "applicant_id",
            "bureau_score",
            "enquiries_last_6m",
            "active_trade_lines",
            "dpd_30_last_12m",
            "dpd_90_ever",
            "written_off_amount_inr",
            "report_pulled_on",
        },
    )

    matches = [row for row in rows if row.get("applicant_id") == args.applicant_id]

    if not matches:
        raise ExternalDataToolError(
            "BUREAU_REPORT_NOT_FOUND",
            "No credit-bureau report exists for this applicant.",
        )

    if len(matches) > 1:
        raise ExternalDataToolError(
            "DUPLICATE_BUREAU_REPORT",
            "Multiple credit-bureau reports exist for this applicant.",
        )

    row = matches[0]

    payload = {
        "applicant_id": args.applicant_id,
        "bureau_score": _parse_int(
            row.get("bureau_score"),
            field_name="bureau_score",
        ),
        "enquiries_last_6m": _parse_int(
            row.get("enquiries_last_6m"),
            field_name="enquiries_last_6m",
        ),
        "active_trade_lines": _parse_int(
            row.get("active_trade_lines"),
            field_name="active_trade_lines",
        ),
        "dpd_30_last_12m": _parse_int(
            row.get("dpd_30_last_12m"),
            field_name="dpd_30_last_12m",
        ),
        "dpd_90_ever": _parse_bool(
            row.get("dpd_90_ever"),
            field_name="dpd_90_ever",
        ),
        "written_off_amount_inr": _parse_decimal(
            row.get("written_off_amount_inr"),
            field_name="written_off_amount_inr",
        ),
        "report_pulled_on": _parse_iso_date(
            row.get("report_pulled_on"),
            field_name="report_pulled_on",
        ),
        "provider_id": provider_id,
    }

    return _validate_output(CreditBureauReport, payload)


def _generate_month_range(start_month: str, end_month: str) -> list[str]:
    """Generate an inclusive YYYY-MM month range."""

    start = datetime.strptime(start_month, "%Y-%m")
    end = datetime.strptime(end_month, "%Y-%m")

    months = []
    year, month = start.year, start.month

    while (year, month) <= (end.year, end.month):
        months.append(f"{year:04d}-{month:02d}")

        month += 1
        if month == 13:
            month = 1
            year += 1

    return months


def _validate_applicant_exists(applicant_id: str) -> None:
    rows = _read_csv(
        DEFAULT_APPLICANTS_PATH,
        dataset_name="applicants",
        required_columns={"applicant_id"},
    )

    matches = [row for row in rows if row.get("applicant_id") == applicant_id]

    if not matches:
        raise ExternalDataToolError(
            "APPLICANT_NOT_FOUND",
            "The applicant does not exist in the mock applicant registry.",
        )

    if len(matches) > 1:
        raise ExternalDataToolError(
            "DUPLICATE_APPLICANT",
            "Multiple applicant records exist for this identifier.",
        )


def get_bank_statement_analysis(
    args: BankStatementLookupInput,
) -> BankStatementAnalysis:
    """
    Retrieve bank statement rows and report actual month coverage.

    Missing months are not interpolated or fabricated. Multiple rows
    within one month are retained individually and flagged.
    """

    _validate_applicant_exists(args.applicant_id)

    rows = _read_csv(
        DEFAULT_BANK_STATEMENTS_PATH,
        dataset_name="bank-statements",
        required_columns={
            "statement_id",
            "applicant_id",
            "month",
            "inflow_inr",
            "outflow_inr",
            "closing_balance_inr",
            "bounced_instruments",
            "avg_daily_balance_inr",
        },
    )

    requested_months = _generate_month_range(
        args.start_month,
        args.end_month,
    )
    requested_month_set = set(requested_months)

    applicant_rows = [
        row for row in rows if row.get("applicant_id") == args.applicant_id
    ]

    records: list[BankStatementRecord] = []
    seen_statement_ids: set[str] = set()

    for row in applicant_rows:
        month = (row.get("month") or "").strip()

        try:
            datetime.strptime(month, "%Y-%m")
        except ValueError as exc:
            raise ExternalDataToolError(
                "INVALID_DATA_SOURCE",
                "A bank statement contains an invalid month.",
            ) from exc

        if month not in requested_month_set:
            continue

        statement_id = (row.get("statement_id") or "").strip()

        if not statement_id:
            raise ExternalDataToolError(
                "INVALID_DATA_SOURCE",
                "A bank statement is missing its statement identifier.",
            )

        if statement_id in seen_statement_ids:
            raise ExternalDataToolError(
                "DUPLICATE_STATEMENT_ID",
                "Duplicate bank statement identifiers were found.",
            )

        seen_statement_ids.add(statement_id)

        payload = {
            "statement_id": statement_id,
            "applicant_id": args.applicant_id,
            "month": month,
            "inflow_inr": _parse_decimal(
                row.get("inflow_inr"),
                field_name="inflow_inr",
            ),
            "outflow_inr": _parse_decimal(
                row.get("outflow_inr"),
                field_name="outflow_inr",
            ),
            "closing_balance_inr": _parse_decimal(
                row.get("closing_balance_inr"),
                field_name="closing_balance_inr",
            ),
            "bounced_instruments": _parse_int(
                row.get("bounced_instruments"),
                field_name="bounced_instruments",
            ),
            "avg_daily_balance_inr": _parse_decimal(
                row.get("avg_daily_balance_inr"),
                field_name="avg_daily_balance_inr",
            ),
        }

        records.append(_validate_output(BankStatementRecord, payload))

    records.sort(key=lambda item: (item.month, item.statement_id))

    record_counts_by_month = Counter(record.month for record in records)

    available_months = sorted(record_counts_by_month)
    missing_months = [
        month for month in requested_months if month not in record_counts_by_month
    ]
    duplicate_months = sorted(
        month for month, count in record_counts_by_month.items() if count > 1
    )

    requested_count = len(requested_months)
    available_count = len(available_months)

    coverage_pct = (
        Decimal(available_count) / Decimal(requested_count) * Decimal("100")
    ).quantize(PERCENT_PRECISION, rounding=ROUND_HALF_UP)

    if available_count == 0:
        coverage_status = "no_data"
    elif available_count == requested_count:
        coverage_status = "complete"
    else:
        coverage_status = "partial"

    return BankStatementAnalysis(
        applicant_id=args.applicant_id,
        start_month=args.start_month,
        end_month=args.end_month,
        requested_month_count=requested_count,
        available_month_count=available_count,
        statement_count=len(records),
        coverage_pct=coverage_pct,
        coverage_status=coverage_status,
        available_months=available_months,
        missing_months=missing_months,
        duplicate_months=duplicate_months,
        records=records,
        data_quality_notes=BANK_DATA_QUALITY_NOTES,
    )
