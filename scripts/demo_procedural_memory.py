from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from app.agents.underwriting import UnderwritingAgent
from app.core.config import LLMConfig
from app.core.llm import LLMClient
from app.domain.external_data_models import CreditBureauLookupInput
from app.services.procedural_memory import ProceduralMemoryStore
from app.services.underwriting_session import UnderwritingSessionService
from app.services.working_memory import (
    WorkingMemoryConfig,
    WorkingMemoryStore,
)
from app.tools import external_data

from scripts.demo_underwriting import (
    REQUIRED_TOOLS,
    RecordingLLM,
    RecordingToolRegistry,
    build_demo_request,
)

OWNER_ID = "wealthpilot-procedural-demo"
ENTITY_ID = "ASH-A-00001"
PROCEDURE_KEY = "bank_statement_review"

PROCEDURE_INSTRUCTION = (
    "In the final summary, include one sentence beginning exactly "
    "'Statement coverage review:' followed by the exact coverage "
    "percentage returned by get_bank_statement_analysis. "
    "Do not invent or round the value. If the tool does not return "
    "coverage_pct, state that coverage could not be established."
)


class ContextRecordingLLM(RecordingLLM):
    """Record the actual messages sent to the configured LLM."""

    def __init__(self, client):
        super().__init__(client)
        self.message_snapshots = []

    def complete(self, messages, **kwargs):
        self.message_snapshots.append(deepcopy(messages))
        return super().complete(messages, **kwargs)


def build_service(database_path: Path, agent):
    memory = WorkingMemoryStore(WorkingMemoryConfig(database_path=database_path))

    return UnderwritingSessionService(
        agent=agent,
        memory=memory,
    )


def seed_procedure(database_path: Path) -> int:
    """Run separately to persist the procedure before analysis."""

    service = build_service(database_path, agent=None)

    procedure = service.remember_procedure(
        owner_id=OWNER_ID,
        entity_id=ENTITY_ID,
        procedure_key=PROCEDURE_KEY,
        instruction=PROCEDURE_INSTRUCTION,
        source="human_confirmation",
    )

    print("=== PROCEDURE SEEDED ===")
    print(f"Procedure ID : {procedure.procedure_id}")
    print(f"Procedure key: {procedure.procedure_key}")
    print(f"Version      : {procedure.version}")
    print(f"Source       : {procedure.source}")
    print(f"Database     : {database_path}")

    return 0


def coverage_variants(value: str) -> set[str]:
    """Return equivalent representations of a tool-reported percentage."""

    percentage = Decimal(value)
    normalized = format(percentage.normalize(), "f")

    variants = {
        format(percentage, "f"),
        normalized,
        f"{normalized}%",
    }

    if percentage == percentage.to_integral_value():
        variants.add(f"{int(percentage)}%")

    return variants


def run_analysis(database_path: Path) -> int:
    config = LLMConfig.from_env()
    recording_llm = ContextRecordingLLM(LLMClient(config))
    registry = RecordingToolRegistry(recording_llm.pending_calls)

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

    service = build_service(database_path, agent)
    request = build_demo_request()

    procedures = service.procedural_memory.get_procedures(
        owner_id=OWNER_ID,
        entity_id=ENTITY_ID,
        task_type="underwriting",
        limit=5,
    )

    procedure = next(
        (item for item in procedures if item.procedure_key == PROCEDURE_KEY),
        None,
    )

    if procedure is None:
        print("ERROR: No seeded procedure found.")
        print("Run the seed command before running the analysis.")
        return 1

    thread_id = "procedural-demo-" + datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    try:
        analysis = service.analyze(
            request,
            owner_id=OWNER_ID,
            thread_id=thread_id,
        )
    except Exception:
        print("\n=== PROCEDURAL DEMO FAILED ===")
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

    # Verify that the procedure was present in the actual LLM messages.
    procedure_contexts = [
        message.get("content", "")
        for messages in recording_llm.message_snapshots
        for message in messages
        if "PROCEDURAL MEMORY" in (message.get("content") or "")
    ]

    procedure_in_prompt = any(
        procedure.instruction in context and str(procedure.version) in context
        for context in procedure_contexts
    )

    # Find the actual bank-statement tool result.
    bank_executions = [
        execution
        for execution in registry.executions
        if execution["tool_name"] == "get_bank_statement_analysis"
        and execution["result"].get("ok") is True
    ]

    bank_data = (
        bank_executions[0]["result"]["data"] if len(bank_executions) == 1 else None
    )

    summary = analysis.summary
    coverage_available = (
        bank_data is not None and bank_data.get("coverage_pct") is not None
    )

    coverage_pct = str(bank_data["coverage_pct"]) if coverage_available else None

    summary_has_checkpoint = "Statement coverage review:" in summary

    summary_has_exact_coverage = coverage_available and any(
        value in summary for value in coverage_variants(coverage_pct)
    )

    # This is an observable output check, not proof that the procedure
    # alone caused the model's behaviour.
    procedure_adhered_to = summary_has_checkpoint and summary_has_exact_coverage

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

    validation = {
        "procedure_persisted": procedure is not None,
        "procedure_version": procedure.version,
        "procedure_retrieved": procedure is not None,
        "procedure_in_actual_llm_context": procedure_in_prompt,
        "bank_statement_tool_succeeded": bank_data is not None,
        "tool_reported_coverage_pct": coverage_pct,
        "summary_has_required_checkpoint": summary_has_checkpoint,
        "summary_contains_tool_reported_coverage": summary_has_exact_coverage,
        "procedure_adhered_to": procedure_adhered_to,
        "missing_required_tools": sorted(missing_tools),
        "invalid_evidence_references": invalid_evidence,
    }

    transcript = {
        "project": "Wealth Pilot",
        "demo_type": "procedural_memory_live_underwriting",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": config.model,
        "fixture": {
            "applicant_id": request.applicant_id,
            "sector": request.sector.value,
            "synthetic": True,
        },
        "procedure": {
            "procedure_id": procedure.procedure_id,
            "procedure_key": procedure.procedure_key,
            "version": procedure.version,
            "source": procedure.source,
            "instruction": procedure.instruction,
        },
        "request": request.model_dump(mode="json"),
        "policy_bureau_lookup": policy_lookup_records,
        "llm_rounds": recording_llm.rounds,
        "tool_executions": registry.executions,
        "risk_analysis": analysis.model_dump(mode="json"),
        "validation": validation,
    }

    output_dir = Path("artifacts")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "procedural_memory_demo.json"
    output_path.write_text(
        json.dumps(
            transcript,
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        encoding="utf-8",
    )

    print("\n=== PROCEDURAL MEMORY DEMO ===")
    print(f"Applicant             : {request.applicant_id}")
    print(f"Model                 : {config.model}")
    print(f"Procedure version     : {procedure.version}")
    print(f"Procedure in LLM input: {procedure_in_prompt}")
    print(f"Bank statement coverage: {coverage_pct}")
    print(f"Required summary line : {summary_has_checkpoint}")
    print(f"Exact coverage stated : {summary_has_exact_coverage}")
    print(f"Procedure adherence   : {procedure_adhered_to}")
    print(f"Risk level            : {analysis.risk_level}")
    print(f"Transcript            : {output_path}")

    print("\n=== MODEL SUMMARY ===")
    print(analysis.summary)

    if missing_tools:
        print("\nDEMO INCOMPLETE: required tools did not all succeed.")
        return 1

    if invalid_evidence:
        print("\nDEMO FAILED: invalid evidence references.")
        return 1

    if not procedure_in_prompt:
        print("\nDEMO FAILED: procedure was not present in the LLM context.")
        return 1

    if not procedure_adhered_to:
        print("\nDEMO FAILED: procedure adherence was not demonstrated.")
        return 1

    print("\nDEMO COMPLETE: procedural behaviour demonstrated.")
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Live procedural-memory underwriting demonstration."
    )

    parser.add_argument(
        "mode",
        choices=("seed", "analyze"),
        help="Seed a procedure or run underwriting in a separate process.",
    )

    parser.add_argument(
        "--db",
        type=Path,
        default=Path("data/wealthpilot/runtime/procedural_demo.sqlite3"),
        help="SQLite database shared by both commands.",
    )

    args = parser.parse_args()
    args.db.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "seed":
        return seed_procedure(args.db)

    return run_analysis(args.db)


if __name__ == "__main__":
    sys.exit(main())
