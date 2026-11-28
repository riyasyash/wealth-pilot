from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TESTS_DIR = PROJECT_ROOT / "tests"

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(TESTS_DIR))

from test_committee_graph import (  # noqa: E402
    FakeCommitteeCritic,
    FakeComplianceReviewer,
    FakeDocumentRAG,
    FakeIntakeAgent,
    FakeRiskReviewer,
    FakeUnderwritingSession,
    graph_input,
)
from app.domain.underwriting_models import ReviewerPrincipal  # noqa: E402
from app.graphs.underwriting import (  # noqa: E402
    build_underwriting_graph,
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
from langgraph.checkpoint.sqlite import SqliteSaver  # noqa: E402


def build_dependencies():
    """Create fresh committee dependencies for the current process."""
    intake = FakeIntakeAgent()
    rag = FakeDocumentRAG()
    session = FakeUnderwritingSession()
    risk_reviewer = FakeRiskReviewer()
    compliance_reviewer = FakeComplianceReviewer()
    critic = FakeCommitteeCritic(verdicts=["escalate"])

    return (
        intake,
        rag,
        session,
        risk_reviewer,
        compliance_reviewer,
        critic,
    )


def build_graph(checkpointer, dependencies):
    (
        intake,
        rag,
        session,
        risk_reviewer,
        compliance_reviewer,
        critic,
    ) = dependencies

    return build_underwriting_graph(
        intake_agent=intake,
        document_rag=rag,
        underwriting_session=session,
        policies=load_policy_bundle(),
        risk_reviewer=risk_reviewer,
        compliance_reviewer=compliance_reviewer,
        committee_critic=critic,
        max_committee_revisions=1,
        checkpointer=checkpointer,
    )


def dependency_call_counts(dependencies):
    (
        intake,
        rag,
        session,
        risk_reviewer,
        compliance_reviewer,
        critic,
    ) = dependencies

    return {
        "intake_calls": len(intake.calls),
        "rag_calls": len(rag.calls),
        "analyst_calls": len(session.calls),
        "risk_reviewer_calls": len(risk_reviewer.calls),
        "compliance_reviewer_calls": len(compliance_reviewer.calls),
        "critic_calls": len(critic.calls),
    }


def start_review(database_path: str, thread_id: str) -> dict:
    dependencies = build_dependencies()
    state = {
        **graph_input(thread_id=thread_id),
    }

    with SqliteSaver.from_conn_string(database_path) as checkpointer:
        checkpointer.setup()
        graph = build_graph(checkpointer, dependencies)

        result = invoke_underwriting_graph(graph, state)
        snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})

        return {
            "paused": "__interrupt__" in result,
            "next": list(snapshot.next),
            "application_id": snapshot.values["application_id"],
            "committee_verdict": (snapshot.values["committee_critique"].verdict),
            **dependency_call_counts(dependencies),
        }


def resume_review(
    database_path: str, thread_id: str, decision: str = "approve"
) -> dict:
    # These are fresh dependencies. Process B has no in-memory state
    # from Process A.
    dependencies = build_dependencies()

    reviewer = ReviewerPrincipal(
        reviewer_id="committee-cross-process-reviewer-001",
        authority="Credit Officer",
        is_named_signatory=False,
    )
    authorization_service = ReviewerAuthorizationService(load_approval_authorities())

    with SqliteSaver.from_conn_string(database_path) as checkpointer:
        checkpointer.setup()
        graph = build_graph(checkpointer, dependencies)

        result = resume_underwriting_graph(
            graph,
            thread_id=thread_id,
            decision={
                "decision": decision,
                "reason": (
                    "Reviewed the persisted committee assessment, "
                    "risk review, compliance review and supporting evidence."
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
            "next": list(snapshot.next),
            "audit_event_types": [
                event["event_type"] for event in result.get("audit_events", [])
            ],
            **dependency_call_counts(dependencies),
        }


def main():
    if len(sys.argv) not in (4, 5):
        raise SystemExit(
            "Usage: committee_checkpoint_process_worker.py "
            "<start|resume> <database_path> <thread_id> [approve|reject]"
        )

    action, database_path, thread_id = sys.argv[1:4]
    decision = sys.argv[4] if len(sys.argv) == 5 else "approve"

    if action == "start":
        output = start_review(database_path, thread_id)
    elif action == "resume":
        output = resume_review(database_path, thread_id, decision)
    else:
        raise SystemExit(f"Unsupported action: {action}")

    print(json.dumps(output, default=str))


if __name__ == "__main__":
    main()
