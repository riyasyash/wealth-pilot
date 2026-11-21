from app.domain.external_data_models import (
    BankStatementAnalysis,
    CreditBureauReport,
)
from app.mcp.client import MCPClient
from app.observability.tracing import start_observation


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

                return CreditBureauReport.model_validate(data)

            except MCPGatewayError:
                raise
            except Exception as exc:
                raise MCPGatewayError(
                    "Credit bureau evidence could not be retrieved."
                ) from exc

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
