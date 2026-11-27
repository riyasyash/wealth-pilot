from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.domain.external_data_models import (
    ApplicantProfileLookupInput,
    BankStatementLookupInput,
    CreditBureauLookupInput,
)
from app.tools import external_data
from app.tools.external_data import (
    ExternalDataToolError,
    get_applicant_profile,
    get_bank_statement_analysis,
    get_credit_bureau_report,
)


def test_credit_bureau_lookup_returns_typed_report():
    result = get_credit_bureau_report(
        CreditBureauLookupInput(applicant_id="ASH-A-00000")
    )

    assert result.applicant_id == "ASH-A-00000"
    assert result.bureau_score == 374
    assert result.enquiries_last_6m == 5
    assert result.active_trade_lines == 0
    assert result.dpd_30_last_12m == 0
    assert result.dpd_90_ever is False
    assert result.written_off_amount_inr == Decimal("900000")
    assert result.report_pulled_on == date(2026, 6, 23)
    assert result.source == "mock_credit_bureau"


def test_credit_bureau_lookup_rejects_unknown_applicant():
    with pytest.raises(ExternalDataToolError) as exc_info:
        get_credit_bureau_report(CreditBureauLookupInput(applicant_id="ASH-A-99999"))

    assert exc_info.value.code == "BUREAU_REPORT_NOT_FOUND"


def test_credit_bureau_lookup_rejects_duplicate_reports(
    monkeypatch,
    tmp_path,
):
    path = tmp_path / "bureau_reports.csv"
    path.write_text(
        "applicant_id,bureau_score,enquiries_last_6m,active_trade_lines,"
        "dpd_30_last_12m,dpd_90_ever,written_off_amount_inr,report_pulled_on\n"
        "ASH-A-00000,700,1,2,0,False,0,2026-06-23\n"
        "ASH-A-00000,710,2,3,0,False,0,2026-06-24\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        external_data,
        "DEFAULT_BUREAU_REPORTS_PATH",
        path,
    )

    with pytest.raises(ExternalDataToolError) as exc_info:
        get_credit_bureau_report(CreditBureauLookupInput(applicant_id="ASH-A-00000"))

    assert exc_info.value.code == "DUPLICATE_BUREAU_REPORT"


def test_credit_bureau_lookup_rejects_invalid_boolean_in_source(
    monkeypatch,
    tmp_path,
):
    path = tmp_path / "bureau_reports.csv"
    path.write_text(
        "applicant_id,bureau_score,enquiries_last_6m,active_trade_lines,"
        "dpd_30_last_12m,dpd_90_ever,written_off_amount_inr,report_pulled_on\n"
        "ASH-A-00000,700,1,2,0,unknown,0,2026-06-23\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        external_data,
        "DEFAULT_BUREAU_REPORTS_PATH",
        path,
    )

    with pytest.raises(ExternalDataToolError) as exc_info:
        get_credit_bureau_report(CreditBureauLookupInput(applicant_id="ASH-A-00000"))

    assert exc_info.value.code == "INVALID_DATA_SOURCE"


def test_bank_statement_lookup_reports_actual_coverage_and_duplicates():
    result = get_bank_statement_analysis(
        BankStatementLookupInput(
            applicant_id="ASH-A-00000",
            start_month="2025-05",
            end_month="2026-04",
        )
    )

    assert result.applicant_id == "ASH-A-00000"
    assert result.requested_month_count == 12
    assert result.available_month_count == 3
    assert result.statement_count == 5
    assert result.coverage_pct == Decimal("25.00")
    assert result.coverage_status == "partial"

    assert result.available_months == [
        "2025-05",
        "2025-07",
        "2026-04",
    ]
    assert result.duplicate_months == ["2025-05"]

    # Duplicate rows remain visible; they are not silently summed.
    may_records = [record for record in result.records if record.month == "2025-05"]
    assert len(may_records) == 3

    assert len(result.missing_months) == 9
    assert "2025-06" in result.missing_months
    assert "2026-03" in result.missing_months

    assert any(
        "not correlated with declared revenue" in note
        for note in result.data_quality_notes
    )


def test_bank_statement_lookup_returns_no_data_for_known_applicant():
    result = get_bank_statement_analysis(
        BankStatementLookupInput(
            applicant_id="ASH-A-00073",
            start_month="2025-02",
            end_month="2026-07",
        )
    )

    assert result.coverage_status == "no_data"
    assert result.statement_count == 0
    assert result.available_month_count == 0
    assert result.coverage_pct == Decimal("0.00")
    assert result.records == []
    assert result.available_months == []
    assert len(result.missing_months) == 18


def test_bank_statement_lookup_rejects_unknown_applicant():
    with pytest.raises(ExternalDataToolError) as exc_info:
        get_bank_statement_analysis(
            BankStatementLookupInput(
                applicant_id="ASH-A-99999",
                start_month="2025-02",
                end_month="2026-07",
            )
        )

    assert exc_info.value.code == "APPLICANT_NOT_FOUND"


@pytest.mark.parametrize(
    "payload",
    [
        {
            "applicant_id": "ASH-A-00000",
            "start_month": "2025-13",
            "end_month": "2026-07",
        },
        {
            "applicant_id": "ASH-A-00000",
            "start_month": "2026-07",
            "end_month": "2025-02",
        },
        {
            "applicant_id": "ASH-A-00000",
            "start_month": "2023-01",
            "end_month": "2026-07",
        },
        {
            "applicant_id": "not-an-applicant-id",
            "start_month": "2025-02",
            "end_month": "2026-07",
        },
    ],
)
def test_bank_statement_input_rejects_invalid_ranges_and_ids(payload):
    with pytest.raises(ValidationError):
        BankStatementLookupInput.model_validate(payload)


def test_missing_bureau_dataset_returns_structured_error(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        external_data,
        "DEFAULT_BUREAU_REPORTS_PATH",
        tmp_path / "missing.csv",
    )

    with pytest.raises(ExternalDataToolError) as exc_info:
        get_credit_bureau_report(CreditBureauLookupInput(applicant_id="ASH-A-00000"))

    assert exc_info.value.to_dict()["code"] == "DATA_SOURCE_UNAVAILABLE"


def test_missing_bank_statement_dataset_returns_structured_error(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        external_data,
        "DEFAULT_BANK_STATEMENTS_PATH",
        tmp_path / "missing.csv",
    )

    with pytest.raises(ExternalDataToolError) as exc_info:
        get_bank_statement_analysis(
            BankStatementLookupInput(
                applicant_id="ASH-A-00000",
                start_month="2025-02",
                end_month="2026-07",
            )
        )

    assert exc_info.value.to_dict()["code"] == "DATA_SOURCE_UNAVAILABLE"


def test_applicant_profile_lookup_returns_verified_financial_data():
    profile = get_applicant_profile(
        ApplicantProfileLookupInput(applicant_id="ASH-A-00015")
    )

    assert profile.applicant_id == "ASH-A-00015"
    assert profile.business_name == "Ray Traders"
    assert profile.sector == "Pharma Packaging"
    assert profile.annual_revenue_inr == Decimal("4500000")
    assert profile.ebitda_inr == Decimal("981707")
    assert profile.existing_debt_inr == Decimal("1849164")
    assert profile.months_operating == 108
    assert profile.source == "mock_applicant_registry"


def test_applicant_profile_lookup_rejects_unknown_applicant():
    with pytest.raises(ExternalDataToolError) as exc_info:
        get_applicant_profile(ApplicantProfileLookupInput(applicant_id="ASH-A-99999"))

    assert exc_info.value.code == "APPLICANT_NOT_FOUND"


def test_applicant_profile_lookup_rejects_duplicate_applicants(tmp_path):
    path = tmp_path / "applicants.csv"
    path.write_text(
        "applicant_id,business_name,sector,annual_revenue_inr,"
        "ebitda_inr,existing_debt_inr,months_operating\n"
        "ASH-A-00015,Ray Traders,Pharma Packaging,4500000,"
        "981707,1849164,108\n"
        "ASH-A-00015,Ray Traders,Pharma Packaging,4500000,"
        "981707,1849164,108\n",
        encoding="utf-8",
    )

    with pytest.raises(ExternalDataToolError) as exc_info:
        get_applicant_profile(
            ApplicantProfileLookupInput(applicant_id="ASH-A-00015"),
            dataset_path=path,
        )

    assert exc_info.value.code == "DUPLICATE_APPLICANT"
