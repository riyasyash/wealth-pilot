from app.mcp.client import MCPClient


class MCPGateway:
    FAIR_LENDING_RESOURCE = "wealthpilot://policies/fair-lending"
    COMMITTEE_PROMPT = "committee_review_prompt"

    def __init__(self, client: MCPClient):
        self.client = client

    def get_credit_bureau_report(self, applicant_id: str) -> dict:
        return self.client.get_credit_bureau_report(applicant_id)

    def get_bank_statement_analysis(
        self,
        applicant_id: str,
        start_month: str,
        end_month: str,
    ) -> dict:
        return self.client.get_bank_statement_analysis(
            applicant_id,
            start_month,
            end_month,
        )

    def get_fair_lending_policy(self) -> str:
        return self.client.read_resource(self.FAIR_LENDING_RESOURCE)

    def get_committee_prompt(self) -> str:
        return self.client.get_prompt(self.COMMITTEE_PROMPT)
