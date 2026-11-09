import json
import sys
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from app.agents.underwriting import UnderwritingAgent
from app.core.config import LLMConfig
from app.core.llm import LLMClient
from app.domain.external_data_models import CreditBureauLookupInput
from app.domain.models import Sector
from app.domain.underwriting_models import UnderwritingRequest
from app.tools import external_data
from app.tools.registry import ToolRegistry

REQUIRED_TOOLS = {
    "calculate_dscr",
    "calculate_loan_interest",
    "convert_currency",
    "get_credit_bureau_report",
    "get_bank_statement_analysis",
}


class RecordingLLM:
    """Delegate to the real LLM client and record its responses."""

    def __init__(self, client):
        self.client = client
        self.pending_calls = []
        self.rounds = []

    def complete(self, messages, **kwargs):
        response = self.client.complete(messages, **kwargs)

        calls = []
        for call in response.tool_calls or ():
            item = {
                "id": call.id,
                "name": call.name,
                "arguments": call.arguments,
            }
            calls.append(item)
            self.pending_calls.append(item)

        self.rounds.append(
            {
                "model": response.model,
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
                "latency_ms": response.latency_ms,
                "cost_usd": response.cost_usd,
                "finish_reason": response.finish_reason,
                "tool_calls": calls,
                "response_content": response.content,
            }
        )

        return response


class RecordingToolRegistry(ToolRegistry):
    """Record actual executions and correlate them to LLM call IDs."""

    def __init__(self, pending_calls):
        super().__init__()
        self.pending_calls = pending_calls
        self.executions = []

    def execute(self, name, arguments_json):
        matching_index = next(
            (
                index
                for index, call in enumerate(self.pending_calls)
                if call["name"] == name and call["arguments"] == arguments_json
            ),
            None,
        )

        call_id = None
        if matching_index is not None:
            call_id = self.pending_calls.pop(matching_index)["id"]

        result = super().execute(name, arguments_json)

        self.executions.append(
            {
                "tool_call_id": call_id,
                "tool_name": name,
                "arguments": json.loads(arguments_json),
                "result": result,
            }
        )

        return result


def build_demo_request():
    """Synthetic applicant fixture used for the capstone demonstration."""

    return UnderwritingRequest(
        applicant_id="ASH-A-00001",
        sector=Sector.AUTO_COMPONENTS,
        requested_amount_inr=Decimal("5100000"),
        requested_tenor_months=36,
        annual_revenue_inr=Decimal("85000000"),
        ebitda_inr=Decimal("16713441"),
        existing_debt_inr=Decimal("34114701"),
        existing_annual_debt_service_inr=Decimal("7238000"),
        current_assets_inr=Decimal("28416000"),
        current_liabilities_inr=Decimal("15299000"),
        months_operating=45,
        statement_start_month="2025-02",
        statement_end_month="2026-07",
        export_receivables_usd=Decimal("310000"),
    )


def main():
    config = LLMConfig.from_env()
    real_llm = LLMClient(config)
    recording_llm = RecordingLLM(real_llm)

    registry = RecordingToolRegistry(recording_llm.pending_calls)

    # The policy engine performs its own bureau lookup independently
    # of LLM-selected tool calls. Record that lookup separately.
    policy_lookup_records = []

    def recording_bureau_lookup(lookup: CreditBureauLookupInput):
        report = external_data.get_credit_bureau_report(lookup)
        policy_lookup_records.append(
            {
                "applicant_id": lookup.applicant_id,
                "result": report.model_dump(mode="json"),
            }
        )
        return report

    agent = UnderwritingAgent(
        recording_llm,
        registry=registry,
        bureau_lookup=recording_bureau_lookup,
    )

    request = build_demo_request()
    try:
        analysis = agent.analyze(request)
    except Exception:
        print("\n=== FAILED DEMO DIAGNOSTICS ===")
        print(
            json.dumps(
                {
                    "llm_rounds": recording_llm.rounds,
                    "tool_executions": registry.executions,
                },
                indent=2,
                ensure_ascii=False,
                default=str,
            )
        )
        raise

    executed_successfully = {
        item["tool_name"]
        for item in registry.executions
        if item["result"].get("ok") is True
    }

    missing_tools = REQUIRED_TOOLS - executed_successfully

    evidence = [item.model_dump(mode="json") for item in analysis.evidence]

    successful_call_ids = {
        item["tool_call_id"]
        for item in registry.executions
        if item["result"].get("ok") is True
    }

    invalid_evidence = [
        item for item in evidence if item["tool_call_id"] not in successful_call_ids
    ]

    transcript = {
        "project": "Wealth Pilot",
        "demo_type": "live_underwriting",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": config.model,
        "fixture": {
            "applicant_id": request.applicant_id,
            "sector": request.sector.value,
            "synthetic": True,
        },
        "request": request.model_dump(mode="json"),
        "policy_bureau_lookup": policy_lookup_records,
        "llm_rounds": recording_llm.rounds,
        "tool_executions": registry.executions,
        "risk_analysis": analysis.model_dump(mode="json"),
        "validation": {
            "required_tools": sorted(REQUIRED_TOOLS),
            "successfully_executed_tools": sorted(executed_successfully),
            "missing_tools": sorted(missing_tools),
            "evidence_count": len(evidence),
            "invalid_evidence_references": invalid_evidence,
        },
    }

    output_dir = Path("artifacts")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "underwriting_demo.json"
    output_path.write_text(
        json.dumps(transcript, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n=== WEALTH PILOT UNDERWRITING DEMO ===")
    print(f"Applicant fixture : {request.applicant_id}")
    print(f"LLM model         : {config.model}")
    print(f"LLM rounds        : {len(recording_llm.rounds)}")
    print(f"Tool executions   : {len(registry.executions)}")
    print(f"Successful tools  : {len(executed_successfully)}")
    print(f"Evidence items    : {len(evidence)}")
    print(f"Risk level        : {analysis.risk_level}")
    print(f"Policy checks     : {len(analysis.policy_checks)}")
    print(f"Transcript        : {output_path}")

    print("\n=== POLICY CHECKS ===")
    for check in analysis.policy_checks:
        print(
            f"{check.rule_id:28} "
            f"{check.status:16} "
            f"observed={check.observed_value} "
            f"threshold={check.threshold}"
        )

    print("\n=== TOOL EXECUTIONS ===")
    for execution in registry.executions:
        result = execution["result"]
        status = "SUCCESS" if result.get("ok") else "FAILED"
        print(
            f"{execution['tool_name']:32} "
            f"{status:8} "
            f"id={execution['tool_call_id']}"
        )

    if missing_tools:
        print("\nDEMO INCOMPLETE")
        print("Missing successful tool executions:", sorted(missing_tools))
        return 1

    if invalid_evidence:
        print("\nDEMO FAILED: invalid evidence references found.")
        return 1

    if not evidence:
        print("\nDEMO INCOMPLETE: no evidence citations were returned.")
        return 1

    print("\nDEMO COMPLETE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
