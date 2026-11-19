from __future__ import annotations

import json
import sys
from pathlib import Path

# Make the project root and test helpers importable when this file is
# launched directly by subprocess.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
TESTS_DIR = PROJECT_ROOT / "tests"

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(TESTS_DIR))

from test_underwriting_graph import (  # noqa: E402
    FakeDocumentRAG,
    FakeIntakeAgent,
    FakeUnderwritingSession,
    graph_input,
)

from app.domain.underwriting_models import (  # noqa: E402
    ReviewerPrincipal,
)
from app.graphs.checkpointing import open_underwriting_graph  # noqa: E402
from app.graphs.underwriting import (  # noqa: E402
    invoke_underwriting_graph,
    resume_underwriting_graph,
)
from app.policies.loader import (  # noqa: E402
    load_approval_authorities,
    load_policy_bundle,
)
from app.services.reviewer_authorization import (  # noqa: E402
    ReviewerAuthorizationService,
)


def build_dependencies():
    """Build fresh service instances for this process."""

    intake = FakeIntakeAgent()
    rag = FakeDocumentRAG()
    session = FakeUnderwritingSession(risk_level="medium")

    return intake, rag, session


def start_review(database_path: str, thread_id: str) -> dict:
    intake, rag, session = build_dependencies()

    state = {
        **graph_input(),
        "thread_id": thread_id,
    }

    with open_underwriting_graph(
        intake_agent=intake,
        document_rag=rag,
        underwriting_session=session,
        policies=load_policy_bundle(),
        checkpoint_db_path=database_path,
    ) as graph:
        result = invoke_underwriting_graph(graph, state)

        snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})

        return {
            "paused": "__interrupt__" in result,
            "next": list(snapshot.next),
            "application_id": snapshot.values["application_id"],
            "intake_calls": len(intake.calls),
            "rag_calls": len(rag.queries),
            "risk_calls": len(session.calls),
        }


def resume_review(database_path: str, thread_id: str) -> dict:
    # These are deliberately new instances. They have no in-memory
    # knowledge of Process A's execution.
    intake, rag, session = build_dependencies()

    reviewer = ReviewerPrincipal(
        reviewer_id="cross-process-reviewer-001",
        authority="Credit Officer",
        is_named_signatory=False,
    )

    authorization_service = ReviewerAuthorizationService(load_approval_authorities())

    with open_underwriting_graph(
        intake_agent=intake,
        document_rag=rag,
        underwriting_session=session,
        policies=load_policy_bundle(),
        checkpoint_db_path=database_path,
    ) as graph:
        result = resume_underwriting_graph(
            graph,
            thread_id=thread_id,
            decision={
                "decision": "approve",
                "reason": (
                    "Reviewed the persisted financial evidence and "
                    "underwriting risk assessment."
                ),
            },
            reviewer=reviewer,
            authorization_service=authorization_service,
        )

        snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})

        return {
            "terminal_status": result["terminal_status"],
            "application_id": result["application_id"],
            "human_review_decision": result["human_review_decision"],
            "audit_event_types": [
                event["event_type"] for event in result.get("audit_events", [])
            ],
            "next": list(snapshot.next),
            "intake_calls": len(intake.calls),
            "rag_calls": len(rag.queries),
            "risk_calls": len(session.calls),
        }


def main():
    if len(sys.argv) != 4:
        raise SystemExit(
            "Usage: checkpoint_process_worker.py "
            "<start|resume> <database_path> <thread_id>"
        )

    action, database_path, thread_id = sys.argv[1:]

    if action == "start":
        output = start_review(database_path, thread_id)
    elif action == "resume":
        output = resume_review(database_path, thread_id)
    else:
        raise SystemExit(f"Unsupported action: {action}")

    print(json.dumps(output, default=str))


if __name__ == "__main__":
    main()
