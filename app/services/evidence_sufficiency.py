from app.domain.evidence_models import EvidenceSufficiency
from app.domain.external_data_models import (
    BankStatementAnalysis,
    CreditBureauReport,
)

REVENUE_VERIFICATION_LIMITATION = (
    "Mock bank statement inflows are not correlated with declared revenue. "
    "Revenue verification remains not_assessable."
)


def evaluate_evidence_sufficiency(
    *,
    applicant_id: str,
    bureau_report: CreditBureauReport | None,
    bank_statement_analysis: BankStatementAnalysis | None,
) -> EvidenceSufficiency:
    """Assess completeness of the required bureau and bank evidence."""

    reasons: list[str] = []
    missing_sources: list[str] = []
    limitations = [REVENUE_VERIFICATION_LIMITATION]

    bureau_available = bureau_report is not None

    if not bureau_available:
        missing_sources.append("credit_bureau_report")
        reasons.append("A credit-bureau report is unavailable.")
    elif bureau_report.applicant_id != applicant_id:
        bureau_available = False
        missing_sources.append("matching_credit_bureau_report")
        reasons.append("The credit-bureau report does not match the applicant.")

    if bank_statement_analysis is None:
        missing_sources.append("bank_statement_analysis")

        return EvidenceSufficiency(
            status="insufficient",
            bureau_report_available=bureau_available,
            bank_statement_coverage_status="unavailable",
            missing_sources=missing_sources,
            reasons=reasons + ["Bank statement analysis is unavailable."],
            limitations=limitations,
        )

    bank = bank_statement_analysis

    if bank.applicant_id != applicant_id:
        missing_sources.append("matching_bank_statement_analysis")
        reasons.append("The bank statement analysis does not match the applicant.")

    requested = bank.requested_month_count
    available = bank.available_month_count

    # Validate the consistency of coverage metadata rather than
    # blindly trusting the provider's coverage_status.
    metadata_valid = (
        requested > 0
        and 0 <= available <= requested
        and len(bank.available_months) == available
        and len(bank.missing_months) == requested - available
        and len(set(bank.available_months)) == len(bank.available_months)
        and len(set(bank.missing_months)) == len(bank.missing_months)
        and not set(bank.available_months).intersection(bank.missing_months)
    )

    if available == 0:
        expected_coverage_status = "no_data"
    elif available < requested:
        expected_coverage_status = "partial"
    else:
        expected_coverage_status = "complete"

    metadata_valid = metadata_valid and bank.coverage_status == expected_coverage_status

    if not metadata_valid:
        missing_sources.append("reliable_bank_statement_coverage")
        reasons.append("Bank statement coverage metadata is internally inconsistent.")

        coverage_status = "unavailable"

    else:
        coverage_status = expected_coverage_status

        if coverage_status == "no_data":
            missing_sources.append("bank_statement_records")
            reasons.append(
                "No bank statement records are available for the requested period."
            )

        elif coverage_status == "partial":
            reasons.append(
                f"Bank statement coverage is incomplete: "
                f"{available} of {requested} requested months are available."
            )

        elif coverage_status == "complete":
            reasons.append(
                f"Bank statement coverage is complete: "
                f"all {requested} requested months are available."
            )

    if bank.duplicate_months:
        limitations.append(
            "Duplicate statement months are present. "
            "Individual statement rows must remain separate."
        )

    if missing_sources:
        status = "insufficient"
    elif coverage_status == "partial":
        status = "limited"
    else:
        status = "sufficient"

    return EvidenceSufficiency(
        status=status,
        bureau_report_available=bureau_available,
        bank_statement_coverage_status=coverage_status,
        requested_month_count=requested,
        available_month_count=available,
        coverage_pct=bank.coverage_pct,
        duplicate_months=bank.duplicate_months,
        missing_sources=missing_sources,
        reasons=reasons,
        limitations=limitations,
    )
