from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.domain.models import Sector
from app.domain.underwriting_models import (
    EvidenceItem,
    RiskAnalysis,
    UnderwritingRequest,
)


def valid_request():
    return {
        "applicant_id": "ASH-A-00000",
        "sector": Sector.LIGHT_ENGINEERING,
        "requested_amount_inr": Decimal("900000"),
        "requested_tenor_months": 36,
        "annual_revenue_inr": Decimal("9748000"),
        "ebitda_inr": Decimal("2633000"),
        "existing_debt_inr": Decimal("1286492"),
        "existing_annual_debt_service_inr": Decimal("296000"),
        "current_assets_inr": Decimal("1386130"),
        "current_liabilities_inr": Decimal("1487000"),
        "months_operating": 28,
        "statement_start_month": "2025-05",
        "statement_end_month": "2026-04",
    }


def test_underwriting_request_accepts_valid_inputs():
    request = UnderwritingRequest.model_validate(valid_request())

    assert request.applicant_id == "ASH-A-00000"
    assert request.requested_amount_inr == Decimal("900000")


@pytest.mark.parametrize(
    "proxy_field",
    [
        "business_name",
        "proprietor_name",
        "city",
        "location",
        "application_language",
    ],
)
def test_underwriting_request_rejects_proxy_fields(proxy_field):
    payload = valid_request()
    payload[proxy_field] = "should-not-be-accepted"

    with pytest.raises(ValidationError):
        UnderwritingRequest.model_validate(payload)


def test_underwriting_request_rejects_ebitda_above_revenue():
    payload = valid_request()
    payload["ebitda_inr"] = Decimal("12000000")

    with pytest.raises(ValidationError):
        UnderwritingRequest.model_validate(payload)


def test_underwriting_request_rejects_reversed_statement_range():
    payload = valid_request()
    payload["statement_start_month"] = "2026-04"
    payload["statement_end_month"] = "2025-05"

    with pytest.raises(ValidationError):
        UnderwritingRequest.model_validate(payload)


def test_risk_analysis_accepts_evidence_backed_assessment():
    analysis = RiskAnalysis(
        risk_level="medium",
        summary="Debt service capacity requires further review.",
        evidence=[
            EvidenceItem(
                tool_name="calculate_dscr",
                tool_call_id="call_dscr_1",
                source="dscr",
                finding='dscr = "1.35"',
            )
        ],
    )

    assert analysis.risk_level == "medium"
    assert len(analysis.evidence) == 1
    assert analysis.evidence[0].tool_call_id == "call_dscr_1"
    assert analysis.evidence[0].source == "dscr"


def test_risk_analysis_rejects_approval_decision_fields():
    with pytest.raises(ValidationError):
        RiskAnalysis(
            risk_level="low",
            summary="Strong financial profile.",
            decision="approved",
        )


def test_underwriting_request_supports_export_receivables():
    payload = valid_request()
    payload["export_receivables_usd"] = Decimal("310000")

    request = UnderwritingRequest.model_validate(payload)

    assert request.export_receivables_usd == Decimal("310000")


def test_underwriting_request_defaults_export_receivables_to_zero():
    request = UnderwritingRequest.model_validate(valid_request())

    assert request.export_receivables_usd == Decimal("0")


def test_underwriting_request_rejects_negative_export_receivables():
    payload = valid_request()
    payload["export_receivables_usd"] = Decimal("-1")

    with pytest.raises(ValidationError):
        UnderwritingRequest.model_validate(payload)


@pytest.mark.parametrize(
    "value", [Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")]
)
def test_underwriting_request_rejects_non_finite_export_receivables(value):
    payload = valid_request()
    payload["export_receivables_usd"] = value

    with pytest.raises(ValidationError):
        UnderwritingRequest.model_validate(payload)
