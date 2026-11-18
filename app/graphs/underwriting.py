from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from langgraph.graph import END, START, StateGraph

from app.graphs.routing import decide_underwriting_route
from app.graphs.state import UnderwritingGraphState

MAX_GRAPH_STEPS = 20


def route_node(state: UnderwritingGraphState) -> dict:
    """Evaluate deterministic policy state and select the next route."""

    decision = decide_underwriting_route(state)

    return {
        "routing_decision": decision,
        "route": decision.route,
        "audit_events": [
            {
                "event_type": "routing_decided",
                "application_id": state.get("application_id"),
                "route": decision.route,
                "reason_code": decision.reason_code,
                "reason": decision.reason,
                "occurred_at": datetime.now(timezone.utc).isoformat(),
            }
        ],
    }


def declined_node(state: UnderwritingGraphState) -> dict:
    """Mark the graph outcome as declined; no external action is performed."""

    return {
        "terminal_status": "declined",
        "audit_events": [
            {
                "event_type": "application_declined",
                "application_id": state.get("application_id"),
                "occurred_at": datetime.now(timezone.utc).isoformat(),
            }
        ],
    }


def human_review_node(state: UnderwritingGraphState) -> dict:
    """Mark the application as requiring human review."""

    return {
        "terminal_status": "pending_human_review",
        "audit_events": [
            {
                "event_type": "human_review_required",
                "application_id": state.get("application_id"),
                "reason_code": state["routing_decision"].reason_code,
                "occurred_at": datetime.now(timezone.utc).isoformat(),
            }
        ],
    }


def auto_approval_candidate_node(
    state: UnderwritingGraphState,
) -> dict:
    """Mark eligibility for auto-approval; do not approve or persist."""

    return {
        "terminal_status": "auto_approval_candidate",
        "audit_events": [
            {
                "event_type": "auto_approval_route_selected",
                "application_id": state.get("application_id"),
                "reason_code": state["routing_decision"].reason_code,
                "occurred_at": datetime.now(timezone.utc).isoformat(),
            }
        ],
    }


def select_route(
    state: UnderwritingGraphState,
) -> Literal[
    "declined",
    "human_review",
    "auto_approval_candidate",
]:
    return {
        "decline": "declined",
        "human_review": "human_review",
        "auto_approve": "auto_approval_candidate",
    }[state["route"]]


def build_underwriting_graph():
    """Build and compile the CP1 underwriting routing graph."""

    builder = StateGraph(UnderwritingGraphState)

    builder.add_node("route", route_node)
    builder.add_node("declined", declined_node)
    builder.add_node("human_review", human_review_node)
    builder.add_node("auto_approval_candidate", auto_approval_candidate_node)

    builder.add_edge(START, "route")

    builder.add_conditional_edges(
        "route",
        select_route,
        {
            "declined": "declined",
            "human_review": "human_review",
            "auto_approval_candidate": "auto_approval_candidate",
        },
    )

    builder.add_edge("declined", END)
    builder.add_edge("human_review", END)
    builder.add_edge("auto_approval_candidate", END)

    return builder.compile()


def invoke_underwriting_graph(
    graph,
    state: UnderwritingGraphState,
) -> UnderwritingGraphState:
    """Invoke the graph with an explicit execution bound."""

    return graph.invoke(
        state,
        config={"recursion_limit": MAX_GRAPH_STEPS},
    )

