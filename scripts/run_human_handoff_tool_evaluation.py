"""Capture a real LLM-selected request_human_review tool call.

Run from the repository root after configuring LLM_MODEL and provider credentials.
The fixture is synthetic and intentionally omits financial evidence so the
Analyst has a legitimate reason to request human review.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from app.agents.underwriting import UnderwritingAgent
from app.core.config import LLMConfig
from app.core.llm import LLMClient
from app.domain.models import Sector
from app.domain.underwriting_models import UnderwritingRequest
from app.tools.registry import ToolRegistry


OUTPUT_PATH = Path("reports/underwriting-human-handoff-tool-run.json")


def progress(message: str) -> None:
    """Emit an immediate, privacy-safe progress message."""
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    print(f"[{timestamp}] {message}", flush=True)


class RecordingLLM:
    """Record only tool-call metadata; never persist prompts or completions."""

    def __init__(self, client: LLMClient):
        self.client = client
        self.calls: list[dict] = []

    def complete(self, messages, **kwargs):
        call_number = len(self.calls) + 1
        offered_tools = [
            item["function"]["name"] for item in kwargs.get("tools", [])
        ]
        tool_choice = kwargs.get("tool_choice", "not specified")
        progress(
            f"LLM call {call_number} started "
            f"(tool_choice={tool_choice}, offered_tools={offered_tools or 'none'}, "
            f"messages={len(messages)})"
        )
        started = time.perf_counter()

        try:
            result = self.client.complete(messages, **kwargs)
        except Exception as exc:
            elapsed = time.perf_counter() - started
            progress(
                f"LLM call {call_number} failed after {elapsed:.1f}s "
                f"(error_type={type(exc).__name__})"
            )
            raise

        elapsed = time.perf_counter() - started
        selected_tools = [
            {
                "tool_call_id": call.id,
                "name": call.name,
                "arguments": json.loads(call.arguments),
            }
            for call in result.tool_calls
        ]
        self.calls.append(
            {
                "model": result.model,
                "tool_choice": kwargs.get("tool_choice"),
                "offered_tools": offered_tools,
                "selected_tools": selected_tools,
                "finish_reason": result.finish_reason,
            }
        )
        progress(
            f"LLM call {call_number} completed in {elapsed:.1f}s "
            f"(finish_reason={result.finish_reason}, "
            f"selected_tools={[call['name'] for call in selected_tools] or 'none'}, "
            f"tokens={result.prompt_tokens}+{result.completion_tokens})"
        )
        return result


class RecordingRegistry(ToolRegistry):
    """Record allowlisted tool executions and their structured results."""

    def __init__(self):
        super().__init__()
        self.executions: list[dict] = []

    def execute(self, name: str, arguments_json: str) -> dict:
        progress(f"Tool execution started: {name}")
        started = time.perf_counter()
        try:
            result = super().execute(name, arguments_json)
        except Exception as exc:
            elapsed = time.perf_counter() - started
            progress(
                f"Tool execution failed: {name} after {elapsed:.1f}s "
                f"(error_type={type(exc).__name__})"
            )
            raise

        elapsed = time.perf_counter() - started
        self.executions.append(
            {
                "name": name,
                "arguments": json.loads(arguments_json),
                "result": result,
            }
        )
        progress(
            f"Tool execution completed: {name} in {elapsed:.1f}s "
            f"(ok={result.get('ok') is True})"
        )
        return result


def main() -> int:
    progress("Starting human-handoff tool evaluation")
    progress("Loading LLM configuration")
    config = LLMConfig.from_env()
    progress(
        f"LLM configured (mode={config.llm_mode}, model={config.model}, "
        f"api_key_loaded={bool(config.api_key)}, api_base={config.api_base})"
    )

    llm = RecordingLLM(LLMClient(config))
    registry = RecordingRegistry()

    progress("Building synthetic underwriting request")
    # Synthetic applicant with deliberately incomplete financial evidence.
    request = UnderwritingRequest(
        applicant_id="ASH-A-00000",
        sector=Sector.LIGHT_ENGINEERING,
        requested_amount_inr="20000000",
        requested_tenor_months=48,
        statement_start_month="2025-01",
        statement_end_month="2026-06",
    )

    progress("Initializing underwriting agent")
    agent = UnderwritingAgent(
        llm,
        registry=registry,
        required_tool_names=set(),
        enable_human_handoff=True,
    )

    progress("Starting UnderwritingAgent.analyze(); waiting for agent workflow")
    analysis_started = time.perf_counter()
    try:
        analysis = agent.analyze(request)
    except Exception as exc:
        elapsed = time.perf_counter() - analysis_started
        progress(
            f"Underwriting analysis failed after {elapsed:.1f}s "
            f"(error_type={type(exc).__name__})"
        )
        raise

    progress(
        f"Underwriting analysis completed in "
        f"{time.perf_counter() - analysis_started:.1f}s"
    )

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

    progress("Building evaluation report")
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
    progress(f"Report written to {OUTPUT_PATH}")
    print(json.dumps(report["assertions"], indent=2), flush=True)

    if not report["passed"]:
        print(
            "The configured model did not complete the expected hand-off tool path. "
            "Inspect the report and model/tool-calling configuration before retrying.",
            file=sys.stderr,
            flush=True,
        )
        return 1

    progress("Human-handoff tool evaluation passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
