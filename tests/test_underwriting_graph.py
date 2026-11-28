from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace

from pydantic import ValidationError

from app.services.reviewer_authorization import (
    ReviewerAuthorizationService,
    ReviewerAuthorizationError,
)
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
from app.domain.underwriting_models import (
    ReviewerPrincipal,
    RiskAnalysis,
    HumanReviewDecision,
)
from app.policies.loader import load_approval_authorities, load_policy_bundle
from langgraph.checkpoint.sqlite import SqliteSaver

from langgraph.checkpoint.memory import InMemorySaver
from app.graphs.checkpointing import open_underwriting_graph
from app.graphs.underwriting import (
    build_underwriting_graph,
    invoke_underwriting_graph,
    resume_underwriting_graph,
)
import json
import subprocess
import sys
from pathlib import Path


class FakeIntakeAgent:
    def __init__(
        self,
        *,
        snapshot=None,
        requested_amount_inr=Decimal("800000"),
    ):
        self.snapshot = snapshot or complete_snapshot()
        self.requested_amount_inr = requested_amount_inr
        self.calls = []

    def extract(self, **kwargs):
        self.calls.append(kwargs)

        application = LoanApplication(
            application_id=kwargs["application_id"],
            applicant_id=kwargs["applicant_id"],
            business_name="Example Foods",
            sector=Sector.FOOD_PROCESSING,
            requested_amount_inr=self.requested_amount_inr,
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
    def __init__(
        self,
        *,
        risk_level="low",
        missing_information=None,
        policy_checks=None,
        human_review_requested=False,
        human_review_reason_code=None,
        human_review_reason=None,
    ):
        self.risk_level = risk_level
        self.human_review_requested = human_review_requested
        self.human_review_reason_code = human_review_reason_code
        self.human_review_reason = human_review_reason
        self.missing_information = missing_information or []
        self.policy_checks = (
            policy_checks
            if policy_checks is not None
            else [
                RuleEvaluation(
                    rule_id="TEST_POLICY",
                    status="pass",
                    observed_value="1.5",
                    threshold="1.25",
                    source="test",
                    explanation="Test policy passed.",
                )
            ]
        )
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
            policy_checks=self.policy_checks,
            human_review_requested=self.human_review_requested,
            human_review_reason_code=self.human_review_reason_code,
            human_review_reason=self.human_review_reason,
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
    requested_amount_inr=Decimal("800000"),
    policy_checks=None,
    human_review_requested=False,
    human_review_reason_code=None,
    human_review_reason=None,
):
    if checkpointer is None:
        checkpointer = InMemorySaver()
    intake = FakeIntakeAgent(
        snapshot=snapshot, requested_amount_inr=requested_amount_inr
    )
    rag = FakeDocumentRAG(abstained=rag_abstained)
    session = FakeUnderwritingSession(
        risk_level=risk_level,
        missing_information=missing_information,
        policy_checks=policy_checks,
        human_review_requested=human_review_requested,
        human_review_reason_code=human_review_reason_code,
        human_review_reason=human_review_reason,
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

    result = invoke_underwriting_graph(graph, graph_input())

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
    assert result["underwriting_request"].applicant_id == "ASH-A-00000"
    assert result["committee_evidence_manifest"] == result["risk_analysis"].evidence


def test_not_assessable_policy_check_routes_to_review_without_changing_risk_flag():
    unassessed_check = RuleEvaluation(
        rule_id="REVENUE_VERIFICATION",
        status="not_assessable",
        observed_value=None,
        threshold="verified revenue required",
        source="bank_statements.csv",
        explanation="Revenue verification is not assessable.",
    )

    graph, _, _, _ = build_test_graph(
        risk_level="low",
        policy_checks=[unassessed_check],
    )

    result = invoke_underwriting_graph(graph, graph_input())

    # This flag describes risk assessment; policy completeness controls routing.
    assert result["risk_analysis"].risk_level == "low"
    assert result["requires_human_review"] is False
    assert result["route"] == "human_review"
    assert result["routing_decision"].reason_code == "POLICY_CHECKS_INCOMPLETE"

    risk_event = next(
        event
        for event in result["audit_events"]
        if event["event_type"] == "risk_assessment_completed"
    )

    assert risk_event["requires_human_review"] is False
    assert risk_event["non_passing_policy_checks"] == [
        {
            "rule_id": "REVENUE_VERIFICATION",
            "status": "not_assessable",
        }
    ]


def test_agent_handoff_request_pauses_existing_human_review():
    graph, _, _, _ = build_test_graph(
        risk_level="low",
        human_review_requested=True,
        human_review_reason_code="insufficient_evidence",
        human_review_reason="Bank statement coverage is incomplete.",
    )

    result = invoke_underwriting_graph(graph, graph_input())

    assert result["requires_human_review"] is True
    assert result["route"] == "human_review"
    assert "__interrupt__" in result
    interrupt_value = result["__interrupt__"][0].value
    assert interrupt_value["agent_handoff_requested"] is True
    assert interrupt_value["agent_handoff_reason_code"] == "insufficient_evidence"
    assert interrupt_value["agent_handoff_reason"] == (
        "Bank statement coverage is incomplete."
    )


def test_medium_risk_requires_human_review():
    graph, _, _, session = build_test_graph(risk_level="medium")

    result = invoke_underwriting_graph(graph, graph_input())

    assert len(session.calls) == 1
    assert result["route"] == "human_review"
    assert "__interrupt__" in result

    snapshot = graph.get_state({"configurable": {"thread_id": "test-thread-001"}})

    assert snapshot.next == ("human_review",)
    assert snapshot.values["routing_decision"].reason_code == ("RISK_REQUIRES_REVIEW")


@pytest.mark.parametrize("risk_level", ["high", "unable_to_assess"])
def test_high_or_unknown_risk_never_auto_approves(risk_level):
    graph, _, _, _ = build_test_graph(risk_level=risk_level)

    result = invoke_underwriting_graph(graph, graph_input())

    assert result["route"] == "human_review"
    assert "__interrupt__" in result

    snapshot = graph.get_state({"configurable": {"thread_id": "test-thread-001"}})

    assert snapshot.next == ("human_review",)
    assert "terminal_status" not in snapshot.values


def test_incomplete_financial_snapshot_still_runs_underwriting():
    snapshot = complete_snapshot().model_copy(
        update={"annual_revenue_inr": None}
    )

    graph, _, _, session = build_test_graph(snapshot=snapshot)

    result = invoke_underwriting_graph(graph, graph_input())

    assert len(session.calls) == 1
    assert session.calls[0]["request"].annual_revenue_inr is None

    assert "annual_revenue_inr" in result["missing_financial_fields"]
    assert result["evidence_complete"] is False
    assert result["requires_human_review"] is True

    assert result["route"] == "human_review"
    assert "__interrupt__" in result

    snapshot_state = graph.get_state(
        {"configurable": {"thread_id": "test-thread-001"}}
    )

    assert snapshot_state.next == ("human_review",)
    assert "underwriting_request" in result
    assert "committee_evidence_manifest" in result


def test_rag_abstention_requires_human_review():
    graph, _, rag, _ = build_test_graph(rag_abstained=True)

    result = invoke_underwriting_graph(graph, graph_input())

    assert len(rag.queries) == 1
    assert result["document_rag_abstained"] is True
    assert result["requires_human_review"] is False
    assert result["route"] == "human_review"


def test_statement_period_is_not_inferred():
    graph, _, _, session = build_test_graph()
    state = graph_input()
    state.pop("statement_start_month")

    with pytest.raises(KeyError):
        invoke_underwriting_graph(graph, state)

    assert session.calls == []


def test_abstained_rag_context_is_not_passed_to_underwriting():
    graph, _, _, session = build_test_graph(rag_abstained=True)

    result = invoke_underwriting_graph(graph, graph_input())

    assert result["route"] == "human_review"
    assert "__interrupt__" in result

    assert len(session.calls) == 1
    assert session.calls[0]["retrieved_policy_context"] is None

    snapshot = graph.get_state({"configurable": {"thread_id": "test-thread-001"}})

    assert snapshot.next == ("human_review",)


def test_medium_risk_stays_in_review_despite_retrieved_policy_context():
    graph, _, _, session = build_test_graph(risk_level="medium")

    result = invoke_underwriting_graph(graph, graph_input())

    assert session.calls[0]["retrieved_policy_context"] is not None
    assert result["route"] == "human_review"
    assert "__interrupt__" in result

    snapshot = graph.get_state({"configurable": {"thread_id": "test-thread-001"}})

    assert snapshot.next == ("human_review",)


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

        first_snapshot = graph.get_state(
            {"configurable": {"thread_id": "test-thread-001"}}
        )
        second_snapshot = graph.get_state(
            {"configurable": {"thread_id": "test-thread-002"}}
        )

        assert first_snapshot.values["application_id"] == "ASH-TEST-001"
        assert second_snapshot.values["application_id"] == "ASH-TEST-002"


@pytest.mark.parametrize(
    ("review_decision", "expected_status"),
    [
        ("approve", "approved_by_human"),
        ("reject", "rejected_by_human"),
        ("request_information", "additional_information_required"),
    ],
)
def test_human_review_resumes_same_execution_without_reprocessing(
    review_decision,
    expected_status,
    reviewer_authorization_service,
    credit_officer,
):
    graph, intake, rag, session = build_test_graph(
        risk_level="medium",
    )

    state = graph_input()
    paused_result = invoke_underwriting_graph(graph, state)

    assert "__interrupt__" in paused_result

    result = resume_underwriting_graph(
        graph,
        thread_id=state["thread_id"],
        decision={
            "decision": review_decision,
            "reason": "Reviewed the financial evidence and risk findings.",
        },
        reviewer=credit_officer,
        authorization_service=reviewer_authorization_service,
    )

    assert result["terminal_status"] == expected_status
    assert len(intake.calls) == 1
    assert len(rag.queries) == 1
    assert len(session.calls) == 1

    recorded = result["human_review_decision"]

    assert recorded["reviewer_id"] == credit_officer.reviewer_id
    assert recorded["authority"] == "Credit Officer"
    assert recorded["decision"] == review_decision
    assert recorded["reason"]
    assert recorded["decided_at"]


def test_invalid_human_review_decision_is_rejected():
    with pytest.raises(ValueError):
        HumanReviewDecision.model_validate(
            {
                "decision": "maybe",
                "reason": "Not a valid decision.",
            }
        )


def test_human_review_requires_a_reason():
    with pytest.raises(ValueError):
        HumanReviewDecision.model_validate(
            {
                "decision": "approve",
                "reason": "",
            }
        )


def test_resume_requires_original_thread_id(
    reviewer_authorization_service, credit_officer
):
    graph, _, _, _ = build_test_graph(risk_level="medium")

    with pytest.raises(ValueError):
        resume_underwriting_graph(
            graph,
            thread_id="",
            decision={
                "decision": "approve",
                "reason": "Reviewed the application.",
            },
            reviewer=credit_officer,
            authorization_service=reviewer_authorization_service,
        )


@pytest.fixture
def reviewer_authorization_service():
    return ReviewerAuthorizationService(load_approval_authorities())


@pytest.fixture
def credit_officer():
    return ReviewerPrincipal(
        reviewer_id="credit-reviewer-001",
        authority="Credit Officer",
    )


def test_resume_records_authenticated_reviewer_identity(
    reviewer_authorization_service,
    credit_officer,
):
    graph, _, _, _ = build_test_graph(risk_level="medium")
    state = graph_input()

    invoke_underwriting_graph(graph, state)

    result = resume_underwriting_graph(
        graph,
        thread_id=state["thread_id"],
        decision={
            "decision": "approve",
            "reason": "Reviewed the application and financial evidence.",
        },
        reviewer=credit_officer,
        authorization_service=reviewer_authorization_service,
    )

    recorded = result["human_review_decision"]

    assert recorded["reviewer_id"] == credit_officer.reviewer_id
    assert recorded["authority"] == "Credit Officer"
    assert recorded["decision"] == "approve"


def test_resume_rejects_approval_above_reviewer_authority(
    reviewer_authorization_service,
    credit_officer,
):
    graph, _, _, _ = build_test_graph(
        risk_level="medium",
        requested_amount_inr=Decimal("1000001"),
    )
    state = graph_input()

    invoke_underwriting_graph(graph, state)

    with pytest.raises(
        ReviewerAuthorizationError,
        match="exceeds",
    ):
        resume_underwriting_graph(
            graph,
            thread_id=state["thread_id"],
            decision={
                "decision": "approve",
                "reason": "Reviewed the financial evidence and risk findings.",
            },
            reviewer=credit_officer,
            authorization_service=reviewer_authorization_service,
        )

    snapshot = graph.get_state({"configurable": {"thread_id": state["thread_id"]}})
    assert snapshot.next == ("human_review",)


def test_resume_rejects_application_not_waiting_for_review(
    reviewer_authorization_service,
    credit_officer,
):
    graph, _, _, _ = build_test_graph(risk_level="low")
    state = graph_input()

    invoke_underwriting_graph(graph, state)

    with pytest.raises(ValueError, match="not awaiting"):
        resume_underwriting_graph(
            graph,
            thread_id=state["thread_id"],
            decision={
                "decision": "approve",
                "reason": "Reviewed the application.",
            },
            reviewer=credit_officer,
            authorization_service=reviewer_authorization_service,
        )


def test_human_review_decision_rejects_client_supplied_reviewer_identity():
    with pytest.raises(ValidationError, match="reviewer_id"):
        HumanReviewDecision.model_validate(
            {
                "reviewer_id": "admin-reviewer",
                "decision": "approve",
                "reason": "Attempting to impersonate an administrator.",
            }
        )


def test_human_review_survives_cross_process_restart(
    tmp_path,
):
    database = tmp_path / "cross-process-underwriting.sqlite3"
    thread_id = "cross-process-review-thread-001"

    worker = Path(__file__).parent / "helpers" / "checkpoint_process_worker.py"

    def run_worker(action: str) -> dict:
        completed = subprocess.run(
            [
                sys.executable,
                str(worker),
                action,
                str(database),
                thread_id,
            ],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            check=True,
        )

        return json.loads(completed.stdout)

    # Process A: execute the graph and pause at human review.
    started = run_worker("start")

    assert started["paused"] is True
    assert started["next"] == ["human_review"]
    assert started["application_id"] == "ASH-TEST-001"

    assert started["intake_calls"] == 1
    assert started["rag_calls"] == 1
    assert started["risk_calls"] == 1

    # Process A has exited. Process B starts with fresh dependencies,
    # reopens SQLite, and resumes the original execution.
    resumed = run_worker("resume")

    assert resumed["terminal_status"] == "approved_by_human"
    assert resumed["application_id"] == "ASH-TEST-001"
    assert resumed["next"] == []

    decision = resumed["human_review_decision"]

    assert decision["decision"] == "approve"
    assert decision["reviewer_id"] == "cross-process-reviewer-001"
    assert decision["authority"] == "Credit Officer"
    assert decision["reason"]
    assert decision["decided_at"]

    # Fresh Process B dependencies prove upstream nodes were not
    # re-executed during recovery.
    assert resumed["intake_calls"] == 0
    assert resumed["rag_calls"] == 0
    assert resumed["risk_calls"] == 0

    assert "human_review_decision_recorded" in resumed["audit_event_types"]
