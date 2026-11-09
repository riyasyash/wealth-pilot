from decimal import Decimal

import pytest

from app.domain.external_data_models import (
    BankStatementAnalysis,
    CreditBureauReport,
)
from app.services.evidence_sufficiency import (
    evaluate_evidence_sufficiency,
)


APPLICANT_ID = "ASH-A-00000"


def bureau_report():
    return CreditBureauReport(
        applicant_id=APPLICANT_ID,
        bureau_score=750,
        enquiries_last_6m=1,
        active_trade_lines=3,
        dpd_30_last_12m=0,
        dpd_90_ever=False,
        written_off_amount_inr=Decimal("0"),
        report_pulled_on="2026-07-01",
    )


def bank_analysis(
    *,
    requested=18,
    available=18,
    coverage_status="complete",
    duplicate_months=None,
):
    available_months = [
        f"2025-{month:02d}"
        for month in range(1, available + 1)
    ]

    missing_months = [
        f"2026-{month:02d}"
        for month in range(1, requested - available + 1)
    ]

    return BankStatementAnalysis(
        applicant_id=APPLICANT_ID,
        start_month="2025-01",
        end_month="2026-06",
        requested_month_count=requested,
        available_month_count=available,
        statement_count=available,
        coverage_pct=(
            Decimal(available) / Decimal(requested) * Decimal("100")
        ).quantize(Decimal("0.01")),
        coverage_status=coverage_status,
        available_months=available_months,
        missing_months=missing_months,
        duplicate_months=duplicate_months or [],
        records=[],
        data_quality_notes=[],
    )


def test_complete_evidence_is_sufficient():
    result = evaluate_evidence_sufficiency(
        applicant_id=APPLICANT_ID,
        bureau_report=bureau_report(),
        bank_statement_analysis=bank_analysis(),
    )

    assert result.status == "sufficient"
    assert result.bureau_report_available is True
    assert result.bank_statement_coverage_status == "complete"
    assert result.available_month_count == 18
    assert result.requested_month_count == 18


def test_partial_bank_coverage_is_limited():
    result = evaluate_evidence_sufficiency(
        applicant_id=APPLICANT_ID,
        bureau_report=bureau_report(),
        bank_statement_analysis=bank_analysis(
            requested=18,
            available=1,
            coverage_status="partial",
        ),
    )

    assert result.status == "limited"
    assert result.coverage_pct == Decimal("5.56")
    assert result.available_month_count == 1
    assert result.requested_month_count == 18


def test_no_bank_statement_data_is_insufficient():
    result = evaluate_evidence_sufficiency(
        applicant_id=APPLICANT_ID,
        bureau_report=bureau_report(),
        bank_statement_analysis=bank_analysis(
            requested=18,
            available=0,
            coverage_status="no_data",
        ),
    )

    assert result.status == "insufficient"
    assert "bank_statement_records" in result.missing_sources


def test_missing_bureau_report_is_insufficient():
    result = evaluate_evidence_sufficiency(
        applicant_id=APPLICANT_ID,
        bureau_report=None,
        bank_statement_analysis=bank_analysis(),
    )

    assert result.status == "insufficient"
    assert "credit_bureau_report" in result.missing_sources


def test_applicant_mismatch_is_insufficient():
    mismatched = bureau_report().model_copy(
        update={"applicant_id": "ASH-A-00001"}
    )

    result = evaluate_evidence_sufficiency(
        applicant_id=APPLICANT_ID,
        bureau_report=mismatched,
        bank_statement_analysis=bank_analysis(),
    )

    assert result.status == "insufficient"
    assert "matching_credit_bureau_report" in result.missing_sources


def test_inconsistent_coverage_metadata_is_insufficient():
    bank = bank_analysis(
        requested=18,
        available=1,
        coverage_status="complete",
    )

    result = evaluate_evidence_sufficiency(
        applicant_id=APPLICANT_ID,
        bureau_report=bureau_report(),
        bank_statement_analysis=bank,
    )

    assert result.status == "insufficient"
    assert "reliable_bank_statement_coverage" in result.missing_sources


def test_duplicate_months_are_reported_as_a_limitation():
    result = evaluate_evidence_sufficiency(
        applicant_id=APPLICANT_ID,
        bureau_report=bureau_report(),
        bank_statement_analysis=bank_analysis(
            duplicate_months=["2025-05"],
        ),
    )

    assert result.status == "sufficient"
    assert result.duplicate_months == ["2025-05"]
    assert any("Duplicate statement months" in item for item in result.limitations)


def test_revenue_verification_remains_a_known_limitation():
    result = evaluate_evidence_sufficiency(
        applicant_id=APPLICANT_ID,
        bureau_report=bureau_report(),
        bank_statement_analysis=bank_analysis(),
    )

    assert any(
        "not correlated with declared revenue" in item
        for item in result.limitations
    )