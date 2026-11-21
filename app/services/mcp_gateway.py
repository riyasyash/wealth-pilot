from app.domain.external_data_models import (
    BankStatementAnalysis,
    CreditBureauReport,
)
from app.mcp.client import MCPClient
from app.observability.tracing import start_observation
import logging
from time import perf_counter

from app.observability.metrics import metrics_collector
from app.observability.tracing import current_observability_context

logger = logging.getLogger(__name__)


class MCPGatewayError(RuntimeError):
    """Raised when an MCP financial-system operation fails."""


class MCPGateway:
    FAIR_LENDING_RESOURCE = "wealthpilot://policies/fair-lending"
    COMMITTEE_PROMPT = "committee_review_prompt"

    def __init__(self, client: MCPClient):
        self.client = client

    @staticmethod
    def _unwrap(payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise MCPGatewayError("Invalid MCP response.")

        if payload.get("ok") is not True:
            error = payload.get("error", {})
            code = error.get("code", "MCP_OPERATION_FAILED")

            raise MCPGatewayError(f"MCP operation failed: {code}")

        data = payload.get("data")

        if not isinstance(data, dict):
            raise MCPGatewayError("MCP returned invalid evidence data.")

        return data

    def get_credit_bureau_report(
        self,
        applicant_id: str,
    ) -> CreditBureauReport:
        started_at = perf_counter()
        success = False
        provider_id = "primary"
        attempts = 0
        fallback_used = False

        context = current_observability_context()
        run_id = context.get("run_id", "unscoped")

        try:
            with start_observation(
                name="tool.get_credit_bureau_report",
                as_type="tool",
                metadata={
                    "service": "mcp",
                    "tool": "get_credit_bureau_report",
                },
            ):
                try:
                    payload = self.client.get_credit_bureau_report(applicant_id)
                    data = self._unwrap(payload)
                    report = CreditBureauReport.model_validate(data)

                    provider_id = report.provider_id
                    attempts = report.retrieval_attempts
                    fallback_used = report.fallback_used
                    success = True

                    return report

                except MCPGatewayError:
                    raise

                except Exception as exc:
                    raise MCPGatewayError(
                        "Credit bureau evidence could not be retrieved."
                    ) from exc

        finally:
            latency_ms = (perf_counter() - started_at) * 1000

            try:
                metrics_collector.record_credit_bureau_call(
                    run_id=run_id,
                    provider_id=provider_id,
                    latency_ms=latency_ms,
                    success=success,
                    attempts=attempts,
                    fallback_used=fallback_used,
                    circuit_breaker_state="unknown",
                )
            except Exception as exc:
                logger.warning(
                    "Credit bureau gateway metrics failed: error_type=%s",
                    type(exc).__name__,
                )

    def get_bank_statement_analysis(
        self,
        applicant_id: str,
        start_month: str,
        end_month: str,
    ) -> BankStatementAnalysis:
        with start_observation(
            name="tool.get_bank_statement_analysis",
            as_type="tool",
            metadata={
                "service": "mcp",
                "tool": "get_bank_statement_analysis",
            },
        ):
            try:
                payload = self.client.get_bank_statement_analysis(
                    applicant_id,
                    start_month,
                    end_month,
                )
                data = self._unwrap(payload)

                return BankStatementAnalysis.model_validate(data)

            except MCPGatewayError:
                raise
            except Exception as exc:
                raise MCPGatewayError(
                    "Bank statement evidence could not be retrieved."
                ) from exc

    def get_fair_lending_policy(self) -> str:
        return self.client.read_resource(self.FAIR_LENDING_RESOURCE)

    def get_committee_prompt(self) -> str:
        return self.client.get_prompt(self.COMMITTEE_PROMPT)
