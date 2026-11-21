from __future__ import annotations
import truststore
truststore.inject_into_ssl()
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


def build_demo_input() -> dict:
    return {
        "application_id": "ASH-M6-DEMO-001",
        "applicant_id": "ASH-A-00001",
        "channel": IntakeChannel.WEB_FORM,
        "owner_id": "wealth-pilot-demo",
        "thread_id": f"m6-demo-{uuid4()}",
        "statement_start_month": "2025-02",
        "statement_end_month": "2026-07",
        "export_receivables_usd": 310000,
        "application_text": """
        Business: Ashoka Auto Components Pvt Ltd
Sector: Auto Components
Requested loan: INR 51,00,000
Tenor: 36 months
Purpose: Purchase machinery and expand production capacity.

Financial information from the applicant:
Annual revenue: INR 2,40,00,000
Annual EBITDA: INR 36,00,000
Existing outstanding debt: INR 25,00,000
Existing annual debt service: INR 8,00,000
Current assets: INR 65,00,000
Current liabilities: INR 30,00,000
Operating history: 96 months
Collateral value: INR 70,00,000

The applicant has provided bank statements for January 2026
through June 2026 and requests assessment of the above facility.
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
            }

            output_dir = Path("artifacts")
            output_dir.mkdir(parents=True, exist_ok=True)

            output_path = output_dir / "committee_underwriting_demo.json"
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

            if not all((risk_review, compliance_review, critique)):
                print(
                    "\nDEMO INCOMPLETE: one or more committee stages did not execute."
                )
                return 1

            print("\nCOMMITTEE DEMO COMPLETE")
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
