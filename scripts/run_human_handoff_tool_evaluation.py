"""Capture a real LLM-selected request_human_review tool call.

Run from the repository root after configuring LLM_MODEL and provider credentials.
The fixture is synthetic and intentionally omits financial evidence so the
Analyst has a legitimate reason to request human review.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from app.agents.underwriting import UnderwritingAgent
from app.core.config import LLMConfig
from app.core.llm import LLMClient
from app.domain.models import Sector
from app.domain.underwriting_models import UnderwritingRequest
from app.tools.registry import ToolRegistry


OUTPUT_PATH = Path("reports/underwriting-human-handoff-tool-run.json")


class RecordingLLM:
    """Record only tool-call metadata; never persist prompts or completions."""

    def __init__(self, client: LLMClient):
        self.client = client
        self.calls: list[dict] = []

    def complete(self, messages, **kwargs):
        result = self.client.complete(messages, **kwargs)
        self.calls.append(
            {
                "model": result.model,
                "tool_choice": kwargs.get("tool_choice"),
                "offered_tools": [
                    item["function"]["name"] for item in kwargs.get("tools", [])
                ],
                "selected_tools": [
                    {
                        "tool_call_id": call.id,
                        "name": call.name,
                        "arguments": json.loads(call.arguments),
                    }
                    for call in result.tool_calls
                ],
                "finish_reason": result.finish_reason,
            }
        )
        return result


class RecordingRegistry(ToolRegistry):
    """Record allowlisted tool executions and their structured results."""

    def __init__(self):
        super().__init__()
        self.executions: list[dict] = []

    def execute(self, name: str, arguments_json: str) -> dict:
        result = super().execute(name, arguments_json)
        self.executions.append(
            {
                "name": name,
                "arguments": json.loads(arguments_json),
                "result": result,
            }
        )
        return result


def main() -> int:
    llm = RecordingLLM(LLMClient(LLMConfig.from_env()))
    registry = RecordingRegistry()

    # Synthetic applicant with deliberately incomplete financial evidence.
    request = UnderwritingRequest(
        applicant_id="ASH-A-00000",
        sector=Sector.LIGHT_ENGINEERING,
        requested_amount_inr="20000000",
        requested_tenor_months=48,
        statement_start_month="2025-01",
        statement_end_month="2026-06",
    )

    agent = UnderwritingAgent(
        llm,
        registry=registry,
        required_tool_names=set(),
        enable_human_handoff=True,
    )
    analysis = agent.analyze(request)

    selected_calls = [
        call
        for completion in llm.calls
        for call in completion["selected_tools"]
        if call["name"] == "request_human_review"
    ]
    handoff_executions = [
        execution
        for execution in registry.executions
        if execution["name"] == "request_human_review"
    ]

    report = {
        "schema_version": "1.0",
        "evaluation_type": "live_analyst_human_handoff_tool_selection",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "fixture": {
            "synthetic": True,
            "scenario": "incomplete_financial_evidence",
            "requested_amount_inr": "20000000",
            "requested_tenor_months": 48,
            "financial_fields_provided": [],
        },
        "model": llm.calls[0]["model"] if llm.calls else None,
        "llm_completions": llm.calls,
        "tool_executions": registry.executions,
        "analyst_result": {
            "risk_level": analysis.risk_level,
            "human_review_requested": analysis.human_review_requested,
            "human_review_reason_code": analysis.human_review_reason_code,
            "human_review_reason": analysis.human_review_reason,
        },
        "assertions": {
            "analyst_selected_handoff_tool": bool(selected_calls),
            "handoff_tool_executed": bool(handoff_executions),
            "structured_handoff_result_ok": bool(
                handoff_executions
                and handoff_executions[0]["result"].get("ok") is True
                and handoff_executions[0]["result"]["data"].get("requested") is True
            ),
            "handoff_metadata_attached_to_analysis": analysis.human_review_requested,
        },
        "privacy": {
            "prompts_persisted": False,
            "completions_persisted": False,
            "applicant_payloads_persisted": False,
            "only_synthetic_fixture_used": True,
        },
        "scope_note": (
            "This report proves live LLM tool selection and structured tool execution. "
            "The graph interrupt/resume path is covered separately by the committed "
            "underwriting graph human-review tests; this script does not resume a reviewer decision."
        ),
    }

    report["passed"] = all(report["assertions"].values())
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Report written to {OUTPUT_PATH}")
    print(json.dumps(report["assertions"], indent=2))

    if not report["passed"]:
        print(
            "The configured model did not complete the expected hand-off tool path. "
            "Inspect the report and model/tool-calling configuration before retrying.",
            file=sys.stderr,
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
