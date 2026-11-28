from app.domain.external_data_models import (
    ApplicantProfileLookupInput,
    BankStatementLookupInput,
)
from app.tools.external_data import (
    get_applicant_profile,
    get_bank_statement_analysis,
)


def test_committee_demo_fixture_has_complete_statement_coverage():
    applicant_id = "ASH-A-00350"

    profile = get_applicant_profile(
        ApplicantProfileLookupInput(applicant_id=applicant_id)
    )

    assert profile.business_name == "Saffron Precision Components Pvt Ltd"
    assert profile.sector == "Auto Components"
    assert profile.annual_revenue_inr == 85000000
    assert profile.ebitda_inr == 24000000
    assert profile.existing_debt_inr == 34000000
    assert profile.months_operating == 96

    statements = get_bank_statement_analysis(
        BankStatementLookupInput(
            applicant_id=applicant_id,
            start_month="2025-02",
            end_month="2026-07",
        )
    )

    assert statements.coverage_status == "complete"
    assert statements.requested_month_count == 18
    assert statements.available_month_count == 18
    assert len(statements.available_months) == 18
    assert statements.duplicate_months == []
    assert statements.missing_months == []

    # The synthetic records must not be represented as verified revenue.
    notes = " ".join(statements.data_quality_notes).lower()
    assert "not correlated" in notes