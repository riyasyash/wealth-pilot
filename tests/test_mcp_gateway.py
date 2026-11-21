from datetime import date
from decimal import Decimal

import pytest

from app.domain.external_data_models import (
    BankStatementAnalysis,
    CreditBureauReport,
)
from app.services.mcp_gateway import MCPGateway, MCPGatewayError
from contextlib import contextmanager


class FakeMCPClient:
    def __init__(
        self,
        *,
        bureau_response=None,
        bank_response=None,
        error=None,
    ):
        self.bureau_response = bureau_response
        self.bank_response = bank_response
        self.error = error
        self.calls = []

    def get_credit_bureau_report(self, applicant_id):
        self.calls.append(("bureau", applicant_id))
        if self.error:
            raise self.error
        return self.bureau_response

    def get_bank_statement_analysis(self, applicant_id, start_month, end_month):
        self.calls.append(("bank", applicant_id, start_month, end_month))
        if self.error:
            raise self.error
        return self.bank_response


def valid_bureau_payload():
    return {
        "ok": True,
        "data": {
            "applicant_id": "ASH-A-00000",
            "bureau_score": 750,
            "enquiries_last_6m": 1,
            "active_trade_lines": 3,
            "dpd_30_last_12m": 0,
            "dpd_90_ever": False,
            "written_off_amount_inr": "0",
            "report_pulled_on": "2026-07-01",
            "source": "mock_credit_bureau",
        },
    }


def valid_bank_payload():
    return {
        "ok": True,
        "data": {
            "applicant_id": "ASH-A-00000",
            "start_month": "2025-01",
            "end_month": "2025-02",
            "requested_month_count": 2,
            "available_month_count": 0,
            "statement_count": 0,
            "coverage_pct": "0",
            "coverage_status": "no_data",
            "available_months": [],
            "missing_months": ["2025-01", "2025-02"],
            "duplicate_months": [],
            "records": [],
            "data_quality_notes": [],
            "source": "mock_bank_statements",
        },
    }


def test_gateway_returns_typed_credit_bureau_report():
    client = FakeMCPClient(bureau_response=valid_bureau_payload())
    gateway = MCPGateway(client)

    result = gateway.get_credit_bureau_report("ASH-A-00000")

    assert isinstance(result, CreditBureauReport)
    assert result.applicant_id == "ASH-A-00000"
    assert result.bureau_score == 750
    assert result.report_pulled_on == date(2026, 7, 1)
    assert client.calls == [("bureau", "ASH-A-00000")]


def test_gateway_returns_typed_bank_statement_analysis():
    client = FakeMCPClient(bank_response=valid_bank_payload())
    gateway = MCPGateway(client)

    result = gateway.get_bank_statement_analysis(
        "ASH-A-00000",
        "2025-01",
        "2025-02",
    )

    assert isinstance(result, BankStatementAnalysis)
    assert result.applicant_id == "ASH-A-00000"
    assert result.coverage_status == "no_data"
    assert result.requested_month_count == 2
    assert result.missing_months == ["2025-01", "2025-02"]
    assert client.calls == [("bank", "ASH-A-00000", "2025-01", "2025-02")]


def test_gateway_rejects_failed_mcp_envelope():
    client = FakeMCPClient(
        bureau_response={
            "ok": False,
            "error": {
                "code": "BUREAU_REPORT_NOT_FOUND",
                "message": "No report found.",
            },
        }
    )
    gateway = MCPGateway(client)

    with pytest.raises(
        MCPGatewayError,
        match="BUREAU_REPORT_NOT_FOUND",
    ):
        gateway.get_credit_bureau_report("ASH-A-00000")


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        {"ok": True},
        {"ok": True, "data": None},
        {"ok": True, "data": []},
        {"ok": True, "data": {"bureau_score": 750}},
    ],
)
def test_gateway_rejects_malformed_or_invalid_bureau_payload(payload):
    client = FakeMCPClient(bureau_response=payload)
    gateway = MCPGateway(client)

    with pytest.raises(MCPGatewayError):
        gateway.get_credit_bureau_report("ASH-A-00000")


def test_gateway_rejects_invalid_bank_payload():
    client = FakeMCPClient(
        bank_response={
            "ok": True,
            "data": {
                "applicant_id": "ASH-A-00000",
                "coverage_pct": "not-a-number",
            },
        }
    )
    gateway = MCPGateway(client)

    with pytest.raises(MCPGatewayError):
        gateway.get_bank_statement_analysis(
            "ASH-A-00000",
            "2025-01",
            "2025-02",
        )


def test_gateway_wraps_mcp_client_failure():
    client = FakeMCPClient(error=RuntimeError("MCP transport unavailable"))
    gateway = MCPGateway(client)

    with pytest.raises(
        MCPGatewayError,
        match="Credit bureau evidence could not be retrieved",
    ):
        gateway.get_credit_bureau_report("ASH-A-00000")


def test_bank_statement_tool_creates_observation(monkeypatch):
    observations = []

    @contextmanager
    def fake_start_observation(**kwargs):
        observations.append(kwargs)
        yield None

    monkeypatch.setattr(
        "app.services.mcp_gateway.start_observation",
        fake_start_observation,
    )

    client = FakeMCPClient(bank_response=valid_bank_payload())
    gateway = MCPGateway(client)

    result = gateway.get_bank_statement_analysis(
        "ASH-A-00000",
        "2025-01",
        "2025-02",
    )

    assert isinstance(result, BankStatementAnalysis)
    assert observations == [
        {
            "name": "tool.get_bank_statement_analysis",
            "as_type": "tool",
            "metadata": {
                "service": "mcp",
                "tool": "get_bank_statement_analysis",
            },
        }
    ]


def test_bank_statement_tool_observation_covers_failures(monkeypatch):
    observations = []

    @contextmanager
    def fake_start_observation(**kwargs):
        observations.append(kwargs)
        yield None

    monkeypatch.setattr(
        "app.services.mcp_gateway.start_observation",
        fake_start_observation,
    )

    client = FakeMCPClient(error=RuntimeError("transport failure"))
    gateway = MCPGateway(client)

    with pytest.raises(
        MCPGatewayError,
        match="Bank statement evidence could not be retrieved",
    ):
        gateway.get_bank_statement_analysis(
            "ASH-A-00000",
            "2025-01",
            "2025-02",
        )

    assert len(observations) == 1
    assert observations[0]["name"] == "tool.get_bank_statement_analysis"


def test_gateway_records_credit_bureau_metrics():
    from unittest.mock import Mock

    from app.domain.external_data_models import CreditBureauReport
    from app.observability.metrics import MetricsCollector
    from app.services import mcp_gateway as gateway_module
    from app.services.mcp_gateway import MCPGateway

    collector = MetricsCollector()
    original_collector = gateway_module.metrics_collector
    gateway_module.metrics_collector = collector

    try:
        report = CreditBureauReport(
            applicant_id="ASH-A-00001",
            bureau_score=750,
            enquiries_last_6m=1,
            active_trade_lines=3,
            dpd_30_last_12m=0,
            dpd_90_ever=False,
            written_off_amount_inr=0,
            report_pulled_on="2026-07-01",
            provider_id="secondary",
            fallback_used=True,
            retrieval_attempts=4,
        )

        client = Mock()
        client.get_credit_bureau_report.return_value = {
            "ok": True,
            "data": report.model_dump(mode="json"),
        }

        gateway = MCPGateway(client)
        result = gateway.get_credit_bureau_report("ASH-A-00001")

        assert result.provider_id == "secondary"

        metrics = collector.snapshot()["credit_bureau"]["overall"]

        assert metrics["calls"] == 1
        assert metrics["successes"] == 1
        assert metrics["attempts"] == 4
        assert metrics["fallback_calls"] == 1
        assert metrics["providers"] == {"secondary": 1}

    finally:
        gateway_module.metrics_collector = original_collector
