"""Capture a real LLM-selected request_human_review tool call.

Run from the repository root after configuring LLM_MODEL and provider credentials.
The fixture is synthetic and intentionally omits financial evidence so the
Analyst has a legitimate reason to request human review.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from app.agents.underwriting import UnderwritingAgent
from app.core.config import LLMConfig
from app.core.llm import LLMClient, LLMClientError
from app.domain.models import Sector
from app.domain.underwriting_models import UnderwritingRequest
from app.tools.registry import ToolRegistry
from app.mcp.client import MCPClient
from app.services.mcp_gateway import MCPGateway


OUTPUT_PATH = Path("reports/m2/human-handoff-tool-run-20261128.json")


def progress(message: str) -> None:
    """Emit an immediate, privacy-safe progress message."""
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    print(f"[{timestamp}] {message}", flush=True)


class RecordingLLM:
    """Record safe call metadata and retry one transient failed completion."""

    MAX_TRANSIENT_RETRIES = 1
    RETRY_DELAY_SECONDS = 2.0

    def __init__(self, client: LLMClient, client_factory=None):
        self.client = client
        self.client_factory = client_factory or (lambda config: LLMClient(config))
        self.calls: list[dict] = []
        self.attempts: list[dict] = []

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

        for attempt_number in range(1, self.MAX_TRANSIENT_RETRIES + 2):
            started = time.perf_counter()
            try:
                result = self.client.complete(messages, **kwargs)
            except LLMClientError as exc:
                elapsed = time.perf_counter() - started
                self.attempts.append(
                    {
                        "call_number": call_number,
                        "attempt_number": attempt_number,
                        "status": "failed",
                        "model": self.client.config.model,
                        "latency_seconds": round(elapsed, 2),
                        "error_type": type(exc).__name__,
                        "provider_error_type": exc.provider_error_type,
                        "status_code": exc.status_code,
                        "provider_attempts": exc.attempts,
                        "retryable": exc.retryable,
                    }
                )
                progress(
                    f"LLM call {call_number} attempt {attempt_number} failed "
                    f"after {elapsed:.1f}s "
                    f"(provider_error={exc.provider_error_type or type(exc).__name__}, "
                    f"status_code={exc.status_code}, retryable={exc.retryable})"
                )

                if exc.retryable and attempt_number <= self.MAX_TRANSIENT_RETRIES:
                    progress(
                        f"Retrying failed evaluation call {call_number} once "
                        "with a fresh LLM client"
                    )
                    self.client = self.client_factory(self.client.config)
                    time.sleep(self.RETRY_DELAY_SECONDS)
                    continue
                raise
            except Exception as exc:
                elapsed = time.perf_counter() - started
                self.attempts.append(
                    {
                        "call_number": call_number,
                        "attempt_number": attempt_number,
                        "status": "failed",
                        "model": self.client.config.model,
                        "latency_seconds": round(elapsed, 2),
                        "error_type": type(exc).__name__,
                        "provider_error_type": None,
                        "status_code": None,
                        "provider_attempts": None,
                        "retryable": False,
                    }
                )
                progress(
                    f"LLM call {call_number} failed after {elapsed:.1f}s "
                    f"(error_type={type(exc).__name__}; not retried)"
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
            completion = {
                "model": result.model,
                "tool_choice": kwargs.get("tool_choice"),
                "offered_tools": offered_tools,
                "selected_tools": selected_tools,
                "finish_reason": result.finish_reason,
            }
            self.calls.append(completion)
            self.attempts.append(
                {
                    "call_number": call_number,
                    "attempt_number": attempt_number,
                    "status": "succeeded",
                    "model": result.model,
                    "latency_seconds": round(elapsed, 2),
                    "error_type": None,
                    "provider_error_type": None,
                    "status_code": None,
                    "provider_attempts": None,
                    "retryable": False,
                }
            )
            progress(
                f"LLM call {call_number} completed in {elapsed:.1f}s "
                f"(finish_reason={result.finish_reason}, "
                f"selected_tools={[call['name'] for call in selected_tools] or 'none'}, "
                f"tokens={result.prompt_tokens}+{result.completion_tokens})"
            )
            return result

        raise RuntimeError("Unreachable: transient retry loop exhausted")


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


def build_report(
    llm: RecordingLLM,
    registry: RecordingRegistry,
    *,
    analysis=None,
    failure: dict | None = None,
) -> dict:
    """Build a report that distinguishes provider failure from tool-selection failure."""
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

    # With no model response, selection is unknown, not a negative result.
    response_received = bool(llm.calls)
    assertions = {
        "analyst_selected_handoff_tool": (
            bool(selected_calls) if response_received else None
        ),
        "handoff_tool_executed": (
            bool(handoff_executions) if response_received else None
        ),
        "structured_handoff_result_ok": (
            bool(
                handoff_executions
                and handoff_executions[0]["result"].get("ok") is True
                and handoff_executions[0]["result"].get("data", {}).get("requested") is True
            )
            if response_received or handoff_executions
            else None
        ),
        "handoff_metadata_attached_to_analysis": (
            analysis.human_review_requested if analysis is not None else None
        ),
    }
    passed = all(value is True for value in assertions.values())
    outcome = "passed" if passed else ("failed" if analysis is not None else "inconclusive")

    return {
        "schema_version": "1.1",
        "evaluation_type": "live_analyst_human_handoff_tool_selection",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": outcome,
        "passed": passed,
        "fixture": {
            "synthetic": True,
            "scenario": "partial_bank_statement_coverage_requires_review",
            "expected_evidence_sufficiency": "limited",
            "requested_amount_inr": "20000000",
            "requested_tenor_months": 48,
            "financial_fields_provided": [],
        },
        "model": llm.calls[0]["model"] if llm.calls else llm.client.config.model,
        "llm_completions": llm.calls,
        "llm_attempts": llm.attempts,
        "tool_executions": registry.executions,
        "analyst_result": (
            {
                "risk_level": analysis.risk_level,
                "evidence_sufficiency_status": (
                    getattr(analysis, "evidence_sufficiency", None).status
                    if getattr(analysis, "evidence_sufficiency", None) is not None
                    else None
                ),
                "human_review_requested": analysis.human_review_requested,
                "human_review_reason_code": analysis.human_review_reason_code,
                "human_review_reason": analysis.human_review_reason,
            }
            if analysis is not None
            else None
        ),
        "assertions": assertions,
        "failure": failure,
        "privacy": {
            "prompts_persisted": False,
            "completions_persisted": False,
            "applicant_payloads_persisted": False,
            "only_synthetic_fixture_used": True,
        },
        "scope_note": (
            "This report proves live LLM tool selection and structured tool execution. "
            "A provider/transport failure is reported as inconclusive and is not treated "
            "as evidence that the analyst declined the handoff. The graph interrupt/resume "
            "path is covered separately by the committed underwriting graph human-review "
            "tests; this script does not resume a reviewer decision."
        ),
    }


def write_report(report: dict) -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    progress(f"Report written to {OUTPUT_PATH}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print a traceback when the live evaluation fails.",
    )
    args = parser.parse_args(argv)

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
        applicant_id="ASH-A-00350",
        sector=Sector.LIGHT_ENGINEERING,
        requested_amount_inr="20000000",
        requested_tenor_months=48,
        statement_start_month="2025-01",
        statement_end_month="2026-06",
    )

    progress("Initializing underwriting agent with committee-equivalent MCP tools")
    analysis_started = time.perf_counter()
    try:
        # Match the committee bootstrap: use MCP-backed tools and keep the
        # MCP client alive for the entire analyst run.
        with MCPClient() as mcp_client:
            gateway = MCPGateway(mcp_client)
            registry._tools = ToolRegistry(mcp_gateway=gateway)._tools
            agent = UnderwritingAgent(
                llm,
                registry=registry,
                enable_human_handoff=True,
            )
            progress("Starting UnderwritingAgent.analyze() with default required tools")
            analysis = agent.analyze(request)
    except Exception as exc:
        elapsed = time.perf_counter() - analysis_started
        failure = {
            "stage": "underwriting_analysis",
            "category": (
                "provider_transient"
                if isinstance(exc, LLMClientError) and exc.retryable
                else "evaluation_error"
            ),
            "error_type": type(exc).__name__,
        }
        if isinstance(exc, LLMClientError):
            failure.update(
                {
                    "provider_error_type": exc.provider_error_type,
                    "status_code": exc.status_code,
                    "provider_attempts": exc.attempts,
                    "retryable": exc.retryable,
                }
            )

        report = build_report(llm, registry, failure=failure)
        write_report(report)
        progress(
            f"Underwriting evaluation inconclusive after {elapsed:.1f}s "
            f"(category={failure['category']}, error_type={failure['error_type']})"
        )
        print(json.dumps(report["assertions"], indent=2), flush=True)
        print(
            "Evaluation did not complete. This is not a model tool-selection failure; "
            "inspect the failure metadata in the report. Re-run after the provider "
            "connection is healthy.",
            file=sys.stderr,
            flush=True,
        )
        if args.debug:
            traceback.print_exc()
        return 2

    progress(
        f"Underwriting analysis completed in "
        f"{time.perf_counter() - analysis_started:.1f}s"
    )

    progress("Building evaluation report")
    report = build_report(llm, registry, analysis=analysis)
    write_report(report)
    print(json.dumps(report["assertions"], indent=2), flush=True)

    if not report["passed"]:
        print(
            "The model completed the evaluation but did not satisfy every hand-off "
            "assertion. Inspect the report for the model response and tool execution.",
            file=sys.stderr,
            flush=True,
        )
        return 1

    progress("Human-handoff tool evaluation passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
