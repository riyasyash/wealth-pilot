from app.core.llm import normalize_json_schema
from app.domain.models import (
    LoanApplication,
    FinancialSnapshot,
    Sector,
    IntakeChannel,
    Decimal,
    ExtractedFinancialSnapshot,
)
import pytest
from pydantic import ValidationError


def test_valid_application():
    application = LoanApplication(
        application_id="ASH-L-00076",
        applicant_id="ASH-A-00076",
        business_name="Douglas Industries",
        sector=Sector.AUTO_COMPONENTS,
        requested_amount_inr=1700000,
        requested_tenor_months=48,
        purpose="Purchase new CNC machinery",
        location="Malegaon",
        channel=IntakeChannel.WEB_FORM,
        received_at="2026-07-24T11:56",
    )

    assert application.requested_amount_inr == Decimal("1700000")


@pytest.mark.parametrize(
    "field,value",
    [
        {"requested_amount_inr", -1700000},
        {"purpose", "abc"},
        {"requested_tenor_months",0},
        {"application_id", "ABC-1-123"},
        {"applicant_id", "ABC-1-123"}
    ],
)
def test_invalid_loan_values_are_rejected(field, value):
    data = {
        "application_id": "ASH-L-00076",
        "applicant_id": "ASH-A-00076",
        "business_name": "Douglas Industries",
        "sector": Sector.AUTO_COMPONENTS,
        "requested_amount_inr": 1700000,
        "requested_tenor_months": 48,
        "purpose": "Purchase new CNC machinery",
        "location": "Malegaon",
        "channel": IntakeChannel.WEB_FORM,
        "received_at": "2026-07-24T11:56",
    }
    data[field] = value
    with pytest.raises(ValidationError):
        LoanApplication.model_validate(data)

def test_invalid_loan_application_ids_are_rejected():
    data = {
        "application_id": "ABC-L-00076",
        "applicant_id": "ABC-A-00076",
        "business_name": "Douglas Industries",
        "sector": Sector.AUTO_COMPONENTS,
        "requested_amount_inr": 1700000,
        "requested_tenor_months": 48,
        "purpose": "Purchase new CNC machinery",
        "location": "Malegaon",
        "channel": IntakeChannel.WEB_FORM,
        "received_at": "2026-07-24T11:56",
    }
    with pytest.raises(ValidationError):
        LoanApplication.model_validate(data)


def test_ebitda_cannot_exceed_revenue():
    invalid_data = {
        "annual_revenue_inr": 1_000_000,
        "ebitda_inr": 2_000_000,
        "existing_debt_inr": 0,
        "months_operating": 12,
    }

    with pytest.raises(ValidationError):
        FinancialSnapshot.model_validate(invalid_data)


@pytest.mark.parametrize(
    "field,value",
    [
        ("annual_revenue_inr", -1000),
        ("annual_revenue_inr", 0),
        ("existing_debt_inr", -100),
        ("months_operating", -1),
        {"ebitda_inr", 500_000,},
        ("annual_revenue_inr", 400000),
        {"annual_revenue_inr", 1_000_000},
        {"existing_debt_inr", 100000},
    ],
)
def test_invalid_financial_values_are_rejected(field, value):
    data = {
        "annual_revenue_inr": 1000000,
        "ebitda_inr": 500000,
        "existing_debt_inr": 100000,
        "current_assets_inr":10000,
        "current_liabilities_inr":10000,
        "months_operating": 24,
        "collateral_value_inr":10000.
    }

    data[field] = value

    with pytest.raises(ValidationError):
        FinancialSnapshot.model_validate(data)

def test_ebitda_cannot_exceed_revenue():
    data = {
        "annual_revenue_inr": 1000000,
        "ebitda_inr": 1500000,
        "existing_debt_inr": 100000,
        "existing_annual_debt_service_inr": 20000,
        "current_assets_inr": 10000,
        "current_liabilities_inr": 10000,
        "months_operating": 24,
        "collateral_value_inr": 10000,
    }

    with pytest.raises(
        ValidationError,
        match="EBITDA cannot exceed annual revenue"
    ):
        FinancialSnapshot.model_validate(data)

def test_ebitda_equal_to_revenue_is_valid():
    data = {
        "annual_revenue_inr": 1_000_000,
        "ebitda_inr": 1_000_000,
        "existing_debt_inr": 100_000,
        "current_assets_inr": 10_000,
        "current_liabilities_inr": 10_000,
        "months_operating": 24,
        "collateral_value_inr": 10_000,
        "existing_annual_debt_service_inr": 20000,
    }

    FinancialSnapshot.model_validate(data)

def test_extracted_financial_snapshot_allows_missing_values():
    snapshot = ExtractedFinancialSnapshot(
        annual_revenue_inr=12_000_000,
        ebitda_inr=2_000_000,
    )

    assert snapshot.annual_revenue_inr == Decimal("12000000")
    assert snapshot.existing_debt_inr is None

    assert "existing_debt_inr" in snapshot.missing_fields
    assert not snapshot.is_complete


def test_zero_is_not_treated_as_missing():
    snapshot = ExtractedFinancialSnapshot(
        annual_revenue_inr=12_000_000,
        ebitda_inr=2_000_000,
        existing_debt_inr=0,
        existing_annual_debt_service_inr=0,
        current_assets_inr=0,
        current_liabilities_inr=0,
        months_operating=0,
        collateral_value_inr=0,
    )

    assert snapshot.is_complete
    assert snapshot.missing_fields == []


def test_incomplete_snapshot_cannot_become_underwriting_snapshot():
    snapshot = ExtractedFinancialSnapshot(
        annual_revenue_inr=12_000_000,
        ebitda_inr=2_000_000,
    )

    with pytest.raises(ValueError, match="Financial snapshot is incomplete"):
        snapshot.to_underwriting_snapshot()


def test_complete_snapshot_can_become_underwriting_snapshot():
    snapshot = ExtractedFinancialSnapshot(
        annual_revenue_inr=12_000_000,
        ebitda_inr=2_000_000,
        existing_debt_inr=1_000_000,
        existing_annual_debt_service_inr=300_000,
        current_assets_inr=5_000_000,
        current_liabilities_inr=2_000_000,
        months_operating=60,
        collateral_value_inr=6_000_000,
    )

    underwriting_snapshot = snapshot.to_underwriting_snapshot()

    assert isinstance(underwriting_snapshot, FinancialSnapshot)
    assert underwriting_snapshot.annual_revenue_inr == 12_000_000


def test_extracted_snapshot_rejects_ebitda_greater_than_revenue():
    with pytest.raises(ValidationError, match="EBITDA cannot exceed"):
        ExtractedFinancialSnapshot(
            annual_revenue_inr=1_000_000,
            ebitda_inr=2_000_000,
        )

def assert_all_properties_required(schema):
    if schema.get("type") == "object":
        properties = schema.get("properties", {})
        required = set(schema.get("required", []))

        assert set(properties.keys()) == required

        for value in properties.values():
            assert_all_properties_required(value)

    for key in ("$defs", "definitions"):
        for definition in schema.get(key, {}).values():
            assert_all_properties_required(definition)

    for key in ("anyOf", "oneOf", "allOf"):
        for subschema in schema.get(key, []):
            assert_all_properties_required(subschema)

    if isinstance(schema.get("items"), dict):
        assert_all_properties_required(schema["items"])

def test_normalize_json_schema_requires_all_properties():
    schema = {
        "type": "object",
        "properties": {
            "business_name": {"type": "string"},
            "financial_snapshot": {
                "$ref": "#/$defs/FinancialSnapshot"
            },
        },
        "$defs": {
            "FinancialSnapshot": {
                "type": "object",
                "properties": {
                    "annual_revenue_inr": {
                        "anyOf": [
                            {"type": "number"},
                            {"type": "null"},
                        ]
                    },
                    "ebitda_inr": {
                        "anyOf": [
                            {"type": "number"},
                            {"type": "null"},
                        ]
                    },
                },
            }
        },
    }

    normalized = normalize_json_schema(schema)

    assert normalized["required"] == [
        "business_name",
        "financial_snapshot",
    ]

    financial_schema = normalized["$defs"]["FinancialSnapshot"]

    assert set(financial_schema["required"]) == {
        "annual_revenue_inr",
        "ebitda_inr",
    }