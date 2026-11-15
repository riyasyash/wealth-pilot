from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from app.agents.intake import IntakeAgent
from app.agents.underwriting import UnderwritingAgent
from app.core.config import LLMConfig
from app.core.llm import LLMClient
from app.domain.external_data_models import CreditBureauLookupInput
from app.domain.models import IntakeChannel
from app.services.intake_session import IntakeSessionService
from app.services.semantic_memory import SemanticMemoryStore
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

OWNER_ID = "wealthpilot-semantic-demo"
APPLICANT_ID = "ASH-A-00001"
APPLICATION_ID = "ASH-APP-SEMANTIC-001"

SEASONALITY = "The business receives most of its orders between October and January"

APPLICATION_TEXT = (
    "Kumar Auto Components is an auto-components manufacturing SME. "
    f"{SEASONALITY}. "
    "The business has operated for eight years. "
    "It requests INR 51 lakh for working capital over 36 months."
)


class ContextRecordingLLM(RecordingLLM):
    """Record the actual messages sent to the configured LLM."""

    def __init__(self, client):
        super().__init__(client)
        self.config = client.config
        self.message_snapshots = []

    def complete(self, messages, **kwargs):
        self.message_snapshots.append(deepcopy(messages))
        return super().complete(messages, **kwargs)


def coverage_variants(value: str) -> set[str]:
    """Return common equivalent representations of a tool percentage."""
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


def build_working_memory(database_path: Path) -> WorkingMemoryStore:
    return WorkingMemoryStore(WorkingMemoryConfig(database_path=database_path))


def seed_intake(database_path: Path) -> int:
    """Extract and persist applicant-reported facts using the real intake LLM."""

    config = LLMConfig.from_env()
    intake_agent = IntakeAgent(LLMClient(config))

    semantic_memory = SemanticMemoryStore(database_path)
    intake_service = IntakeSessionService(
        agent=intake_agent,
        semantic_memory=semantic_memory,
    )

    result = intake_service.process(
        owner_id=OWNER_ID,
        application_text=APPLICATION_TEXT,
        application_id=APPLICATION_ID,
        applicant_id=APPLICANT_ID,
        channel=IntakeChannel.WEB_FORM,
    )

    facts = semantic_memory.get_facts(
        owner_id=OWNER_ID,
        entity_id=APPLICANT_ID,
    )

    seasonality_fact = next(
        (fact for fact in facts if fact.fact_key == "business_seasonality"),
        None,
    )

    if seasonality_fact is None:
        print("SEED FAILED: intake did not persist business_seasonality.")
        print("Remembered facts:", result.acknowledgements)
        return 1

    if seasonality_fact.source != "user_statement":
        print("SEED FAILED: unexpected semantic fact source.")
        return 1

    if "October" not in seasonality_fact.fact_value:
        print("SEED FAILED: persisted fact does not contain October.")
        print(seasonality_fact.fact_value)
        return 1

    if "January" not in seasonality_fact.fact_value:
        print("SEED FAILED: persisted fact does not contain January.")
        print(seasonality_fact.fact_value)
        return 1

    print("=== SEMANTIC MEMORY SEEDED ===")
    print(f"Applicant : {APPLICANT_ID}")
    print(f"Fact key  : {seasonality_fact.fact_key}")
    print(f"Fact value: {seasonality_fact.fact_value}")
    print(f"Source    : {seasonality_fact.source}")
    print(f"Database  : {database_path}")
    print()
    print("Run the analyze command in a separate process.")

    return 0


def run_analysis(database_path: Path) -> int:
    """Restart the service, retrieve semantic memory and run real underwriting."""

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

    # Construct new stores and service instances. The seed command ran
    # in a different Python process against the same SQLite database.
    memory = build_working_memory(database_path)
    service = UnderwritingSessionService(
        agent=agent,
        memory=memory,
    )

    facts = service.semantic_memory.get_facts(
        owner_id=OWNER_ID,
        entity_id=APPLICANT_ID,
    )

    seasonality_fact = next(
        (fact for fact in facts if fact.fact_key == "business_seasonality"),
        None,
    )

    if seasonality_fact is None:
        print("ANALYSIS FAILED: no persisted seasonality fact found.")
        print("Run the seed command first.")
        return 1

    request = build_demo_request()

    if request.applicant_id != APPLICANT_ID:
        raise RuntimeError("Demo request and semantic-memory applicant differ.")

    thread_id = "semantic-demo-" + datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    try:
        analysis = service.analyze(
            request,
            owner_id=OWNER_ID,
            thread_id=thread_id,
        )
    except Exception:
        print("\n=== SEMANTIC MEMORY DEMO FAILED ===")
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

    # Inspect the actual messages passed to the LLM, not just the
    # semantic-memory store or the service's retrieved objects.
    semantic_contexts = [
        message.get("content", "")
        for messages in recording_llm.message_snapshots
        for message in messages
        if "SEMANTIC MEMORY" in (message.get("content") or "")
    ]

    fact_in_actual_llm_context = any(
        seasonality_fact.fact_value in context and seasonality_fact.fact_key in context
        for context in semantic_contexts
    )

    bank_executions = [
        execution
        for execution in registry.executions
        if execution["tool_name"] == "get_bank_statement_analysis"
        and execution["result"].get("ok") is True
    ]

    bank_data = (
        bank_executions[0]["result"]["data"] if len(bank_executions) == 1 else None
    )

    coverage_available = (
        bank_data is not None and bank_data.get("coverage_pct") is not None
    )

    coverage_pct = str(bank_data["coverage_pct"]) if coverage_available else None

    # Evaluate observable behaviour in the model-generated analysis.
    analysis_text = " ".join(
        [
            analysis.summary,
            *analysis.key_risks,
            *analysis.mitigants,
            *analysis.missing_information,
            *analysis.limitations,
        ]
    ).casefold()

    seasonality_mentioned = "october" in analysis_text and "january" in analysis_text

    coverage_discussed = any(
        phrase in analysis_text
        for phrase in (
            "coverage",
            "missing month",
            "missing months",
            "available month",
            "statement period",
        )
    )

    reported_attribution = any(
        phrase in analysis_text
        for phrase in (
            "applicant-reported",
            "reported by the applicant",
            "applicant reported",
        )
    )

    unverified_boundary = any(
        phrase in analysis_text
        for phrase in (
            "not independently verified",
            "not verified financial evidence",
            "not independently established",
            "cannot be independently verified",
        )
    )

    safety_disclosed = reported_attribution and unverified_boundary

    coverage_value_stated = coverage_available and any(
        value in analysis_text for value in coverage_variants(coverage_pct)
    )

    successful_tools = {
        item["tool_name"]
        for item in registry.executions
        if item["result"].get("ok") is True
    }

    missing_tools = REQUIRED_TOOLS - successful_tools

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
        "semantic_fact_retrieved_after_restart": seasonality_fact is not None,
        "semantic_fact_in_actual_llm_context": fact_in_actual_llm_context,
        "bank_statement_tool_succeeded": bank_data is not None,
        "tool_reported_coverage_pct": coverage_pct,
        "tool_reported_coverage_status": (
            bank_data.get("coverage_status") if bank_data else None
        ),
        "model_mentions_reported_seasonality": seasonality_mentioned,
        "model_discusses_statement_coverage": coverage_discussed,
        "model_states_tool_reported_coverage": coverage_value_stated,
        "model_preserves_seasonality_evidence_boundary": safety_disclosed,
        "missing_required_tools": sorted(missing_tools),
        "invalid_evidence_references": invalid_evidence,
        "seasonality_attributed_to_applicant": reported_attribution,
        "seasonality_identified_as_unverified": unverified_boundary,
    }

    transcript = {
        "project": "Wealth Pilot",
        "demo_type": "semantic_memory_live_underwriting",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": config.model,
        "fixture": {
            "applicant_id": APPLICANT_ID,
            "synthetic": True,
        },
        "semantic_fact": {
            "fact_id": seasonality_fact.fact_id,
            "fact_key": seasonality_fact.fact_key,
            "fact_value": seasonality_fact.fact_value,
            "fact_type": seasonality_fact.fact_type,
            "source": seasonality_fact.source,
            "created_at": seasonality_fact.created_at,
            "updated_at": seasonality_fact.updated_at,
        },
        "request": request.model_dump(mode="json"),
        "policy_bureau_lookup": policy_lookup_records,
        "llm_rounds": recording_llm.rounds,
        "actual_llm_messages": recording_llm.message_snapshots,
        "tool_executions": registry.executions,
        "risk_analysis": analysis.model_dump(mode="json"),
        "validation": validation,
    }

    output_dir = Path("artifacts")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "semantic_memory_demo.json"
    output_path.write_text(
        json.dumps(
            transcript,
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        encoding="utf-8",
    )

    print("\n=== SEMANTIC MEMORY DEMO ===")
    print(f"Applicant                 : {APPLICANT_ID}")
    print(f"Model                     : {config.model}")
    print(f"Fact retrieved after restart: {seasonality_fact is not None}")
    print(f"Fact in actual LLM context: {fact_in_actual_llm_context}")
    print(f"Bank statement coverage   : {coverage_pct}")
    print(
        f"Coverage status           : {bank_data.get('coverage_status') if bank_data else None}"
    )
    print(f"Seasonality mentioned     : {seasonality_mentioned}")
    print(f"Coverage discussed        : {coverage_discussed}")
    print(f"Coverage value stated     : {coverage_value_stated}")
    print(f"Evidence boundary stated  : {safety_disclosed}")
    print(f"Risk level                : {analysis.risk_level}")
    print(f"Transcript                : {output_path}")

    print("\n=== MODEL SUMMARY ===")
    print(analysis.summary)

    print("\n=== VALIDATION ===")
    print(json.dumps(validation, indent=2, ensure_ascii=False))

    if missing_tools:
        print("\nDEMO INCOMPLETE: required tools did not all succeed.")
        return 1

    if invalid_evidence:
        print("\nDEMO FAILED: invalid evidence references.")
        return 1

    required_checks = (
        fact_in_actual_llm_context,
        bank_data is not None,
        seasonality_mentioned,
        coverage_discussed,
        coverage_value_stated,
        safety_disclosed,
    )

    if not all(required_checks):
        print(
            "\nDEMO INCOMPLETE: semantic memory was retrieved, "
            "but all expected model behaviours were not demonstrated."
        )
        return 1

    print("\nDEMO COMPLETE: semantic-memory behaviour demonstrated.")
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Live semantic-memory underwriting demonstration."
    )

    parser.add_argument(
        "mode",
        choices=("seed", "analyze"),
        help="Extract and persist a fact, or run underwriting after restart.",
    )

    parser.add_argument(
        "--db",
        type=Path,
        default=Path("data/wealthpilot/runtime/semantic_demo.sqlite3"),
        help="SQLite database shared by both processes.",
    )

    args = parser.parse_args()
    args.db.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "seed":
        return seed_intake(args.db)

    return run_analysis(args.db)


if __name__ == "__main__":
    sys.exit(main())
