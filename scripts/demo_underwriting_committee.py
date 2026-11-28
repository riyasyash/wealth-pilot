from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from app.core.config import LLMConfig
from app.core.llm import LLMClient
from app.domain.models import IntakeChannel
from app.graphs.underwriting import invoke_underwriting_graph
from app.policies.loader import load_policy_bundle
from app.services.financial_document_rag import FinancialDocumentRAG
from app.services.semantic_index import SemanticIndexStore
from app.services.working_memory import WorkingMemoryStore
from app.bootstrap import open_committee_underwriting_graph
from app.observability.metrics import metrics_collector
from app.observability.tracing import (
    flush_tracing,
    pseudonymize,
    trace_id_for_thread,
)


def build_demo_input() -> dict:
    return {
        "application_id": "ASH-M6-DEMO-001",
        "applicant_id": "ASH-A-00350",
        "channel": IntakeChannel.WEB_FORM,
        "owner_id": "wealth-pilot-demo",
        "thread_id": f"m6-demo-{uuid4()}",
        "statement_start_month": "2025-02",
        "statement_end_month": "2026-07",
        "export_receivables_usd": 0,
        "user_id": "wealth-pilot-demo-user",
        "application_text": """
        Business: Saffron Precision Components Pvt Ltd
Sector: Auto Components
Requested loan: INR 51,00,000
Tenor: 36 months
Purpose: Purchase machinery and expand production capacity.

Financial information from the applicant:
Annual revenue: INR 8,50,00,000
Annual EBITDA: INR 2,40,00,000
Existing outstanding debt: INR 3,40,00,000
Existing annual debt service: INR 72,38,000
Current assets: INR 2,84,16,000
Current liabilities: INR 1,52,99,000
Operating history: 96 months
Collateral value: INR 1,01,22,000

The applicant has provided bank statements covering
February 2025 through July 2026 and requests assessment
of the above facility.
        """,
    }


def main() -> int:
    config = LLMConfig.from_env()
    llm = LLMClient(config)

    policies = load_policy_bundle()
    memory = WorkingMemoryStore()

    # Use the existing indexed domain corpus.
    with SemanticIndexStore() as store:
        if store.count() == 0:
            raise RuntimeError(
                "The document index is empty. Run "
                "'python -m scripts.index_corpus' first."
            )

        document_rag = FinancialDocumentRAG(
            llm=llm,
            store=store,
        )

        state = build_demo_input()

        with open_committee_underwriting_graph(
            llm=llm,
            memory=memory,
            document_rag=document_rag,
            policies=policies,
            checkpoint_db_path=(
                "data/wealthpilot/runtime/m6-committee-checkpoints.sqlite3"
            ),
            max_committee_revisions=1,
        ) as graph:
            result = invoke_underwriting_graph(graph, state)
            # The graph's metric context uses a pseudonymized thread ID.
            metrics_run_id = pseudonymize(state["thread_id"])
            langfuse_trace_id = trace_id_for_thread(state["thread_id"])
            metrics_snapshot = metrics_collector.snapshot(run_id=metrics_run_id)
            run_metrics = metrics_snapshot["runs"].get(
                metrics_run_id,
                {
                    "overall": {},
                    "agents": {},
                },
            )
            bureau_metrics = metrics_snapshot["credit_bureau"]["overall"]
            print("\n=== GRAPH DIAGNOSTICS ===")
            print("Result keys:", sorted(result.keys()))

            interrupts = result.get("__interrupt__", [])
            print("Interrupts:", interrupts)
            snapshot = result.get("financial_snapshot")

            print("\n=== FINANCIAL INPUT DIAGNOSTICS ===")
            print("Snapshot:", snapshot)
            print("Complete:", snapshot.is_complete if snapshot else False)
            print(
                "Missing fields:",
                snapshot.missing_fields if snapshot else "No snapshot",
            )
            print("Policy checks:", len(result.get("policy_checks", [])))
            print("Risk analysis:", result.get("risk_analysis"))

            for key in (
                "intake_result",
                "loan_application",
                "financial_snapshot",
                "underwriting_request",
                "risk_analysis",
                "routing_decision",
            ):
                value = result.get(key)
                print(f"{key}: {'PRESENT' if value is not None else 'MISSING'}")
            evidence = result.get("committee_evidence_manifest", [])
            risk_review = result.get("risk_review")
            compliance_review = result.get("compliance_review")
            critique = result.get("committee_critique")
            assessment = result.get("committee_assessment")

            transcript = {
                "project": "Wealth Pilot",
                "demo_type": "live_multi_agent_committee",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "model": config.model,
                "fixture": {
                    "application_id": state["application_id"],
                    "applicant_id": state["applicant_id"],
                    "synthetic": True,
                },
                "risk_analysis": result.get("risk_analysis"),
                "risk_review": risk_review,
                "compliance_review": compliance_review,
                "committee_critique": critique,
                "committee_assessment": assessment,
                "committee_evidence_manifest": evidence,
                "routing_decision": result.get("routing_decision"),
                "terminal_status": result.get("terminal_status"),
                "committee_escalated_to_human": any(
                    event.get("event_type") == "committee_escalated_to_human"
                    for event in result.get("audit_events", [])
                ),
                "human_review_paused": bool(result.get("__interrupt__")),
                "audit_events": result.get("audit_events", []),
                "observability": {
                    "run_id": metrics_run_id,
                    "langfuse_trace_id": langfuse_trace_id,
                    "metrics": run_metrics,
                    "credit_bureau": bureau_metrics,
                },
                "committee_review_ready": result.get(
                    "committee_review_ready",
                    False,
                ),
                "requires_human_review": result.get(
                    "requires_human_review",
                    False,
                ),
                "evidence_complete": result.get(
                    "evidence_complete",
                    False,
                ),
            }

            output_path = Path("reports/m7/committee-observability.json")
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                json.dumps(
                    transcript,
                    indent=2,
                    ensure_ascii=False,
                    default=lambda value: (
                        value.model_dump(mode="json")
                        if hasattr(value, "model_dump")
                        else str(value)
                    ),
                ),
                encoding="utf-8",
            )
            flush_tracing()

            # Keep Langfuse evidence separate from the committee transcript.
            # Never persist prompts, completions, applicant details, or tool payloads.
            overall = run_metrics.get("overall", {})
            trace_evidence = {
                "project": "Wealth Pilot",
                "evidence_type": "live_langfuse_trace",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "trace": {
                    "trace_id": langfuse_trace_id,
                    "root_observation": "wealth-pilot-underwriting",
                },
                "llm": {
                    "configured_model": config.model,
                    "calls": overall.get("calls", 0),
                    "successes": overall.get("successes", 0),
                    "failures": overall.get("failures", 0),
                    "input_tokens": overall.get("input_tokens", 0),
                    "output_tokens": overall.get("output_tokens", 0),
                    "total_tokens": overall.get("total_tokens", 0),
                    "cost_usd": overall.get("cost_usd"),
                    "cost_sources": overall.get("cost_sources", {}),
                    "cost_coverage": overall.get("cost_coverage", 0),
                    "cost_unknown_calls": overall.get("cost_unknown_calls", 0),
                    "latency_ms": overall.get("latency_ms", {}),
                    "retries": overall.get("retries", 0),
                    "circuit_breaker_rejections": overall.get(
                        "circuit_breaker_rejections", 0
                    ),
                    "fallback_calls": overall.get("fallback_calls", 0),
                },
                "generation_instrumentation": {
                    "observation_name": "llm.completion",
                    "fields_sent_by_client": [
                        "model",
                        "model_parameters",
                        "usage_details.input_tokens",
                        "usage_details.output_tokens",
                        "cost_details.total",
                        "metadata.provider",
                        "metadata.llm_mode",
                        "metadata.retry_count",
                        "metadata.fallback_used",
                        "metadata.circuit_breaker_state",
                    ],
                    "ui_field_verification": "pending",
                },
                "privacy": {
                    "prompts_included": False,
                    "completions_included": False,
                    "applicant_data_included": False,
                    "tool_payloads_included": False,
                },
            }

            evidence_path = Path("reports/m7/langfuse-trace-evidence.json")
            evidence_path.parent.mkdir(parents=True, exist_ok=True)
            evidence_path.write_text(
                json.dumps(trace_evidence, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

            print(f"Langfuse trace ID     : {langfuse_trace_id}")
            print(f"Langfuse evidence     : {evidence_path}")

            print("\n=== WEALTH PILOT M6 COMMITTEE DEMO ===")
            print(f"Model                 : {config.model}")
            print(
                f"Risk analysis         : {'OK' if result.get('risk_analysis') else 'MISSING'}"
            )
            print(f"Risk review           : {'OK' if risk_review else 'MISSING'}")
            print(f"Compliance review     : {'OK' if compliance_review else 'MISSING'}")
            print(f"Committee critique   : {'OK' if critique else 'MISSING'}")
            print(f"Evidence items        : {len(evidence)}")
            print(f"Terminal status       : {result.get('terminal_status')}")
            print(
                "Committee escalated  : "
                f"{any(event.get('event_type') == 'committee_escalated_to_human' for event in result.get('audit_events', []))}"
            )
            print(f"Human review paused  : {bool(result.get('__interrupt__'))}")
            print(f"Final route          : {result.get('route')}")
            print(f"Transcript            : {output_path}")

            if not all((risk_review, compliance_review, critique, assessment)):
                print(
                    "\nDEMO INCOMPLETE: one or more committee stages did not execute."
                )
                return 1

            print("\nCOMMITTEE DEMO COMPLETE")
            print("\n=== M7 OBSERVABILITY KPIs ===")

            overall = run_metrics["overall"]

            print(f"LLM calls             : {overall.get('calls', 0)}")
            print(f"Success rate          : {overall.get('success_rate', 0):.2%}")
            print(f"Error rate            : {overall.get('error_rate', 0):.2%}")
            print(f"Input tokens          : {overall.get('input_tokens', 0)}")
            print(f"Output tokens         : {overall.get('output_tokens', 0)}")
            print(f"Total tokens          : {overall.get('total_tokens', 0)}")
            known_cost = overall.get("cost_usd")

            print(
                "Known cost subtotal   : " f"${known_cost:.6f}"
                if known_cost is not None
                else "Known cost subtotal   : unavailable"
            )
            print(f"Cost coverage         : " f"{overall.get('cost_coverage', 0):.1%}")
            print(f"Cost sources          : {overall.get('cost_sources', {})}")
            print(f"Unpriced LLM calls    : " f"{overall.get('cost_unknown_calls', 0)}")
            print(
                f"Average latency       : {overall.get('latency_ms', {}).get('avg', 0)} ms"
            )
            print(
                f"P95 latency           : {overall.get('latency_ms', {}).get('p95', 0)} ms"
            )
            print(f"Retries               : {overall.get('retries', 0)}")
            print(
                "Circuit rejections    : "
                f"{overall.get('circuit_breaker_rejections', 0)}"
            )
            print("\n=== CREDIT BUREAU KPIs ===")
            print(f"Lookups               : {bureau_metrics['calls']}")
            print(f"Success rate          : {bureau_metrics['success_rate']:.2%}")
            print(f"Error rate            : {bureau_metrics['error_rate']:.2%}")
            print(f"Total attempts        : {bureau_metrics['attempts']}")
            print(f"Retries               : {bureau_metrics['retries']}")
            print(f"Fallback calls        : {bureau_metrics['fallback_calls']}")
            print(f"Fallback rate         : {bureau_metrics['fallback_rate']:.2%}")
            print(
                f"Average latency       : " f"{bureau_metrics['latency_ms']['avg']} ms"
            )
            print(
                f"P95 latency           : " f"{bureau_metrics['latency_ms']['p95']} ms"
            )
            print(f"Providers             : {bureau_metrics['providers']}")

            print("\n=== PER-AGENT METRICS ===")

            for agent_name, agent_metrics in sorted(run_metrics["agents"].items()):
                latency = agent_metrics["latency_ms"]
                agent_cost = agent_metrics.get("cost_usd")
                cost_display = (
                    f"${agent_cost:.6f}" if agent_cost is not None else "unknown"
                )
                print(
                    f"{agent_name:24} "
                    f"calls={agent_metrics['calls']:3} "
                    f"success={agent_metrics['success_rate']:.1%} "
                    f"tokens={agent_metrics['total_tokens']:6} "
                    f"cost={cost_display:>12} "
                    f"sources={agent_metrics.get('cost_sources', {})} "
                    f"avg={latency['avg']:.1f}ms "
                    f"p95={latency['p95']:.1f}ms"
                )
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
