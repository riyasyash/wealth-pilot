import json
from decimal import Decimal

from app.domain.financial_models import DSCRResult
from app.tools import external_data, financial
from app.tools.registry import ToolRegistry

EXPECTED_TOOLS = {
    "calculate_dscr",
    "calculate_loan_interest",
    "convert_currency",
    "get_credit_bureau_report",
    "get_bank_statement_analysis",
    "request_human_review",
}


def test_registry_exposes_five_financial_tools_and_human_handoff():
    registry = ToolRegistry()

    assert set(registry.names) == EXPECTED_TOOLS


def test_registry_generates_function_schemas():
    registry = ToolRegistry()

    schemas = registry.get_tool_schemas()

    assert len(schemas) == 6

    for schema in schemas:
        assert schema["type"] == "function"
        assert schema["function"]["name"] in EXPECTED_TOOLS
        assert schema["function"]["parameters"]["type"] == "object"
        assert schema["function"]["parameters"]["additionalProperties"] is False


def test_registry_returns_typed_human_review_handoff():
    registry = ToolRegistry()

    result = registry.execute(
        "request_human_review",
        json.dumps(
            {
                "reason_code": "insufficient_evidence",
                "reason": "Bank statement coverage is incomplete.",
            }
        ),
    )

    assert result == {
        "ok": True,
        "data": {
            "requested": True,
            "reason_code": "insufficient_evidence",
            "reason": "Bank statement coverage is incomplete.",
        },
    }


def test_registry_validates_human_review_handoff_reason():
    registry = ToolRegistry()

    result = registry.execute(
        "request_human_review",
        json.dumps(
            {
                "reason_code": "approve_anyway",
                "reason": "Approve the loan.",
            }
        ),
    )

    assert result["ok"] is False
    assert result["error"]["code"] == "ARGUMENT_VALIDATION_FAILED"


def test_registry_rejects_unknown_tool():
    registry = ToolRegistry()

    result = registry.execute("delete_applicant", "{}")

    assert result["ok"] is False
    assert result["error"]["code"] == "UNKNOWN_TOOL"


def test_registry_rejects_malformed_json():
    registry = ToolRegistry()

    result = registry.execute("calculate_dscr", "{invalid")

    assert result["ok"] is False
    assert result["error"]["code"] == "INVALID_JSON"


def test_registry_rejects_non_object_arguments():
    registry = ToolRegistry()

    result = registry.execute("calculate_dscr", "[]")

    assert result["ok"] is False
    assert result["error"]["code"] == "INVALID_ARGUMENTS"


def test_registry_validates_arguments_before_execution(monkeypatch):
    called = False

    def should_not_execute(args):
        nonlocal called
        called = True
        raise AssertionError("Handler must not run")

    monkeypatch.setattr(financial, "calculate_dscr", should_not_execute)
    registry = ToolRegistry()

    result = registry.execute(
        "calculate_dscr",
        json.dumps(
            {
                "ebitda_inr": "1000000",
                "existing_annual_debt_service_inr": "100000",
                "proposed_loan_amount_inr": "500000",
                "tenor_months": 36,
                "unexpected_field": "not allowed",
            }
        ),
    )

    assert result["ok"] is False
    assert result["error"]["code"] == "ARGUMENT_VALIDATION_FAILED"
    assert called is False


def test_registry_executes_validated_tool_and_serializes_result(monkeypatch):
    def fake_calculate_dscr(args):
        assert args.proposed_loan_amount_inr == Decimal("500000")

        return DSCRResult(
            ebitda_inr=Decimal("1000000"),
            existing_annual_debt_service_inr=Decimal("100000"),
            proposed_loan_amount_inr=Decimal("500000"),
            tenor_months=36,
            assessment_rate_pct=Decimal("14"),
            monthly_emi_inr=Decimal("17080.00"),
            proposed_annual_debt_service_inr=Decimal("204960.00"),
            total_annual_debt_service_inr=Decimal("304960.00"),
            dscr=Decimal("3.2791"),
        )

    monkeypatch.setattr(financial, "calculate_dscr", fake_calculate_dscr)
    registry = ToolRegistry()

    result = registry.execute(
        "calculate_dscr",
        json.dumps(
            {
                "ebitda_inr": "1000000",
                "existing_annual_debt_service_inr": "100000",
                "proposed_loan_amount_inr": "500000",
                "tenor_months": 36,
            }
        ),
    )

    assert result["ok"] is True
    assert result["data"]["dscr"] == "3.2791"
    assert result["data"]["currency"] == "INR"


def test_registry_converts_expected_tool_errors_to_structured_errors(
    monkeypatch,
):
    def fail_with_expected_error(args):
        raise financial.FinancialToolError(
            "REFERENCE_DATA_UNAVAILABLE",
            "The financial reference-rate dataset is unavailable.",
        )

    monkeypatch.setattr(financial, "calculate_dscr", fail_with_expected_error)
    registry = ToolRegistry()

    result = registry.execute(
        "calculate_dscr",
        json.dumps(
            {
                "ebitda_inr": "1000000",
                "existing_annual_debt_service_inr": "100000",
                "proposed_loan_amount_inr": "500000",
                "tenor_months": 36,
            }
        ),
    )

    assert result["ok"] is False
    assert result["error"]["code"] == "REFERENCE_DATA_UNAVAILABLE"


def test_registry_hides_unexpected_exception_details(monkeypatch):
    def fail_unexpectedly(args):
        raise RuntimeError("secret internal implementation detail")

    monkeypatch.setattr(
        external_data,
        "get_credit_bureau_report",
        fail_unexpectedly,
    )
    registry = ToolRegistry()

    result = registry.execute(
        "get_credit_bureau_report",
        json.dumps({"applicant_id": "ASH-A-00000"}),
    )

    assert result["ok"] is False
    assert result["error"]["code"] == "TOOL_EXECUTION_FAILED"
    assert "secret" not in result["error"]["message"]


def test_registry_tool_descriptions_include_usage_and_return_contract():
    registry = ToolRegistry()

    schemas = registry.get_tool_schemas()

    for schema in schemas:
        description = schema["function"]["description"]

        assert "Use when:" in description
        assert "Do not use when:" in description
        assert "Returns:" in description


def test_registry_routes_external_tools_through_mcp_gateway():
    class FakeMCPGateway:
        def get_credit_bureau_report(self, applicant_id):
            assert applicant_id == "ASH-A-00000"
            return {"bureau_score": 750}

        def get_bank_statement_analysis(self, applicant_id, start_month, end_month):
            assert applicant_id == "ASH-A-00000"
            return {"coverage_pct": 100}

    registry = ToolRegistry(mcp_gateway=FakeMCPGateway())

    bureau = registry.execute(
        "get_credit_bureau_report",
        json.dumps({"applicant_id": "ASH-A-00000"}),
    )

    assert bureau["ok"] is True
    assert bureau["data"]["bureau_score"] == 750


def test_registry_routes_bank_statement_lookup_through_mcp_gateway():
    class FakeMCPGateway:
        def get_credit_bureau_report(self, applicant_id):
            raise AssertionError("Bureau lookup should not be called")

        def get_bank_statement_analysis(self, applicant_id, start_month, end_month):
            assert applicant_id == "ASH-A-00000"
            assert start_month == "2025-01"
            assert end_month == "2025-12"

            return {
                "applicant_id": applicant_id,
                "start_month": start_month,
                "end_month": end_month,
                "coverage_pct": "100",
                "coverage_status": "complete",
            }

    registry = ToolRegistry(mcp_gateway=FakeMCPGateway())

    result = registry.execute(
        "get_bank_statement_analysis",
        json.dumps(
            {
                "applicant_id": "ASH-A-00000",
                "start_month": "2025-01",
                "end_month": "2025-12",
            }
        ),
    )

    assert result["ok"] is True
    assert result["data"]["applicant_id"] == "ASH-A-00000"
    assert result["data"]["coverage_pct"] == "100"
