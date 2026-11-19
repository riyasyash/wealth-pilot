from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace

import pytest

from app.domain.models import (
    ExtractedFinancialSnapshot,
    ExtractionMetadata,
    IntakeChannel,
    IntakeResult,
    LoanApplication,
    Sector,
)
from app.domain.policy_models import RuleEvaluation
from app.domain.rag_models import (
    DocumentCitation,
    FinancialDocumentAnswer,
)
from app.domain.underwriting_models import RiskAnalysis
from app.graphs.underwriting import build_underwriting_graph
from app.policies.loader import load_policy_bundle
from langgraph.checkpoint.sqlite import SqliteSaver

from app.graphs.underwriting import (
    build_underwriting_graph,
    invoke_underwriting_graph,
)


class FakeIntakeAgent:
    def __init__(self, *, snapshot=None):
        self.snapshot = snapshot or complete_snapshot()
        self.calls = []

    def extract(self, **kwargs):
        self.calls.append(kwargs)

        application = LoanApplication(
            application_id=kwargs["application_id"],
            applicant_id=kwargs["applicant_id"],
            business_name="Example Foods",
            sector=Sector.FOOD_PROCESSING,
            requested_amount_inr=Decimal("800000"),
            requested_tenor_months=24,
            purpose="Working capital for inventory",
            channel=kwargs["channel"],
            received_at=datetime.now(timezone.utc),
        )

        return IntakeResult(
            loan_application=application,
            financial_snapshot=self.snapshot,
            raw_narrative=kwargs["application_text"],
            extraction_metadata=ExtractionMetadata(
                provider="test",
                model="test-model",
                attempts=1,
            ),
        )


class FakeDocumentRAG:
    def __init__(self, *, abstained=False):
        self.abstained = abstained
        self.queries = []

    def answer(self, query):
        self.queries.append(query)

        citations = (
            []
            if self.abstained
            else [
                DocumentCitation(
                    chunk_id="chunk-001",
                    source_id="source-001",
                    document_id="policy-001",
                    document_title="Underwriting Policy",
                    chunk_index=0,
                    source_path="policies/underwriting.md",
                    page_number=1,
                )
            ]
        )

        return FinancialDocumentAnswer(
            answer=(
                "No supporting policy evidence was retrieved."
                if self.abstained
                else "Relevant underwriting policy evidence was retrieved."
            ),
            abstained=self.abstained,
            citations=citations,
        )


class FakeUnderwritingSession:
    def __init__(self, *, risk_level="low", missing_information=None):
        self.risk_level = risk_level
        self.missing_information = missing_information or []
        self.calls = []

    def analyze(
        self,
        request,
        *,
        owner_id,
        thread_id,
        retrieved_policy_context=None,
    ):
        self.calls.append(
            {
                "request": request,
                "owner_id": owner_id,
                "thread_id": thread_id,
                "retrieved_policy_context": retrieved_policy_context,
            }
        )

        return RiskAnalysis(
            risk_level=self.risk_level,
            summary="Test underwriting assessment.",
            missing_information=self.missing_information,
            policy_checks=[
                RuleEvaluation(
                    rule_id="TEST_POLICY",
                    status="pass",
                    observed_value="1.5",
                    threshold="1.25",
                    source="test",
                    explanation="Test policy passed.",
                )
            ],
        )


def complete_snapshot():
    return ExtractedFinancialSnapshot(
        annual_revenue_inr=Decimal("9000000"),
        ebitda_inr=Decimal("2000000"),
        existing_debt_inr=Decimal("500000"),
        existing_annual_debt_service_inr=Decimal("100000"),
        current_assets_inr=Decimal("2000000"),
        current_liabilities_inr=Decimal("1000000"),
        months_operating=36,
        collateral_value_inr=Decimal("1000000"),
    )


def graph_input():
    return {
        "application_text": ("Example Foods requests INR 800000 for working capital."),
        "application_id": "ASH-TEST-001",
        "applicant_id": "ASH-A-00000",
        "channel": IntakeChannel.WEB_FORM,
        "owner_id": "test-owner",
        "thread_id": "test-thread-001",
        "statement_start_month": "2025-02",
        "statement_end_month": "2026-07",
    }


def build_test_graph(
    *,
    snapshot=None,
    risk_level="low",
    missing_information=None,
    rag_abstained=False,
    checkpointer=None,
):
    intake = FakeIntakeAgent(snapshot=snapshot)
    rag = FakeDocumentRAG(abstained=rag_abstained)
    session = FakeUnderwritingSession(
        risk_level=risk_level,
        missing_information=missing_information,
    )

    graph = build_underwriting_graph(
        intake_agent=intake,
        document_rag=rag,
        underwriting_session=session,
        policies=load_policy_bundle(),
        checkpointer=checkpointer,
    )

    return graph, intake, rag, session


def test_graph_integrates_intake_rag_and_underwriting():
    graph, intake, rag, session = build_test_graph()

    result = graph.invoke(graph_input())

    assert len(intake.calls) == 1
    assert len(rag.queries) == 1
    assert len(session.calls) == 1

    assert result["loan_application"].application_id == "ASH-TEST-001"
    assert result["risk_analysis"].risk_level == "low"
    assert result["document_rag_abstained"] is False
    assert len(result["document_citations"]) == 1

    request = session.calls[0]["request"]
    assert request.applicant_id == "ASH-A-00000"
    assert request.statement_start_month == "2025-02"
    assert request.statement_end_month == "2026-07"

    assert session.calls[0]["owner_id"] == "test-owner"
    assert session.calls[0]["thread_id"] == "test-thread-001"
    assert result["route"] == "auto_approve"
    assert result["terminal_status"] == "auto_approval_candidate"

    retrieved_context = session.calls[0]["retrieved_policy_context"]

    assert retrieved_context is not None
    assert retrieved_context.abstained is False
    assert len(retrieved_context.citations) == 1
    assert retrieved_context.citations[0].source_id == "source-001"


def test_medium_risk_requires_human_review():
    graph, _, _, session = build_test_graph(risk_level="medium")

    result = graph.invoke(graph_input())

    assert len(session.calls) == 1
    assert result["route"] == "human_review"
    assert result["terminal_status"] == "pending_human_review"
    assert result["routing_decision"].reason_code == "RISK_REQUIRES_REVIEW"


@pytest.mark.parametrize("risk_level", ["high", "unable_to_assess"])
def test_high_or_unknown_risk_never_auto_approves(risk_level):
    graph, _, _, _ = build_test_graph(risk_level=risk_level)

    result = graph.invoke(graph_input())

    assert result["route"] == "human_review"
    assert result["terminal_status"] == "pending_human_review"


def test_incomplete_financial_snapshot_skips_underwriting():
    snapshot = complete_snapshot().model_copy(update={"annual_revenue_inr": None})

    graph, _, _, session = build_test_graph(snapshot=snapshot)

    result = graph.invoke(graph_input())

    assert session.calls == []
    assert result["risk_level"] == "unable_to_assess"
    assert result["route"] == "human_review"
    assert result["terminal_status"] == "pending_human_review"


def test_rag_abstention_requires_human_review():
    graph, _, rag, _ = build_test_graph(rag_abstained=True)

    result = graph.invoke(graph_input())

    assert len(rag.queries) == 1
    assert result["document_rag_abstained"] is True
    assert result["route"] == "human_review"


def test_statement_period_is_not_inferred():
    graph, _, _, session = build_test_graph()
    state = graph_input()
    state.pop("statement_start_month")

    with pytest.raises(KeyError):
        graph.invoke(state)

    assert session.calls == []


def test_abstained_rag_context_is_not_passed_to_underwriting():
    graph, _, _, session = build_test_graph(rag_abstained=True)

    result = graph.invoke(graph_input())

    assert result["route"] == "human_review"
    assert result["terminal_status"] == "pending_human_review"

    assert len(session.calls) == 1
    assert session.calls[0]["retrieved_policy_context"] is None


def test_medium_risk_stays_in_review_despite_retrieved_policy_context():
    graph, _, _, session = build_test_graph(risk_level="medium")

    result = graph.invoke(graph_input())

    assert session.calls[0]["retrieved_policy_context"] is not None
    assert result["route"] == "human_review"
    assert result["terminal_status"] == "pending_human_review"

def test_checkpoint_state_survives_graph_recreation(tmp_path):
    database = tmp_path / "underwriting-checkpoints.sqlite3"
    state = graph_input()

    config = {
        "configurable": {
            "thread_id": state["thread_id"],
        }
    }

    # First graph instance: execute and persist.
    with SqliteSaver.from_conn_string(str(database)) as checkpointer:
        checkpointer.setup()

        graph, _, _, _ = build_test_graph(
            checkpointer=checkpointer,
        )

        result = invoke_underwriting_graph(graph, state)

        assert result["terminal_status"] == "auto_approval_candidate"

        snapshot = graph.get_state(config)

        assert snapshot.values["application_id"] == state["application_id"]
        assert snapshot.values["terminal_status"] == "auto_approval_candidate"
        assert snapshot.next == ()

    # Simulate process restart: create a new saver and graph instance.
    with SqliteSaver.from_conn_string(str(database)) as checkpointer:
        checkpointer.setup()

        graph, _, _, _ = build_test_graph(
            checkpointer=checkpointer,
        )

        snapshot = graph.get_state(config)

        assert snapshot.values["application_id"] == state["application_id"]
        assert snapshot.values["terminal_status"] == "auto_approval_candidate"
        assert snapshot.next == ()


def test_checkpoint_threads_are_isolated(tmp_path):
    database = tmp_path / "underwriting-checkpoints.sqlite3"

    first_state = graph_input()
    second_state = {
        **graph_input(),
        "application_id": "ASH-TEST-002",
        "applicant_id": "ASH-A-00002",
        "thread_id": "test-thread-002",
    }

    with SqliteSaver.from_conn_string(str(database)) as checkpointer:
        checkpointer.setup()

        graph, _, _, _ = build_test_graph(
            checkpointer=checkpointer,
        )

        invoke_underwriting_graph(graph, first_state)
        invoke_underwriting_graph(graph, second_state)

        first_snapshot = graph.get_state({
            "configurable": {"thread_id": "test-thread-001"}
        })
        second_snapshot = graph.get_state({
            "configurable": {"thread_id": "test-thread-002"}
        })

        assert first_snapshot.values["application_id"] == "ASH-TEST-001"
        assert second_snapshot.values["application_id"] == "ASH-TEST-002"