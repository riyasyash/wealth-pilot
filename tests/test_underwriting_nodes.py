from decimal import Decimal
from types import SimpleNamespace

from app.domain.policy_models import RuleEvaluation
from app.domain.underwriting_models import RiskAnalysis
from app.graphs.routing import RoutingDecision
from app.policies.loader import load_policy_bundle
import pytest

from app.domain.models import ExtractedFinancialSnapshot, IntakeChannel, Sector
from app.domain.rag_models import (
    DocumentCitation,
    FinancialDocumentAnswer,
)
from app.graphs.underwriting import (
    auto_approval_candidate_node,
    declined_node,
    intake_node,
    document_evidence_node,
    risk_scoring_node,
    route_node,
    select_route,
)


class FakeIntakeAgent:
    def __init__(self):
        self.calls = []

        self.application = SimpleNamespace(
            application_id="ASH-TEST-001",
            applicant_id="ASH-A-00000",
            requested_amount_inr=Decimal("800000"),
            requested_tenor_months=24,
        )

        self.snapshot = SimpleNamespace(
            annual_revenue_inr=Decimal("9000000"),
        )

    def extract(self, **kwargs):
        self.calls.append(kwargs)

        return SimpleNamespace(
            loan_application=self.application,
            financial_snapshot=self.snapshot,
            missing_financial_fields=[],
            validation_status="valid",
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


def test_intake_node_extracts_and_returns_application():
    agent = FakeIntakeAgent()

    state = {
        "application_text": "Example Foods requests INR 800000.",
        "application_id": "ASH-TEST-001",
        "applicant_id": "ASH-A-00000",
        "channel": IntakeChannel.WEB_FORM,
    }

    result = intake_node(state, intake_agent=agent)

    assert len(agent.calls) == 1

    assert agent.calls[0] == {
        "application_text": state["application_text"],
        "application_id": state["application_id"],
        "applicant_id": state["applicant_id"],
        "channel": IntakeChannel.WEB_FORM,
    }

    assert result["loan_application"] is agent.application
    assert result["financial_snapshot"] is agent.snapshot
    assert result["missing_financial_fields"] == []

    assert result["requested_amount_inr"] == Decimal("800000")

    assert len(result["audit_events"]) == 1

    event = result["audit_events"][0]

    assert event["event_type"] == "intake_completed"
    assert event["application_id"] == "ASH-TEST-001"
    assert event["validation_status"] == "valid"
    assert event["occurred_at"]


@pytest.mark.parametrize("abstained", [False, True])
def test_document_evidence_node_preserves_rag_result(abstained):
    rag = FakeDocumentRAG(abstained=abstained)

    application = SimpleNamespace(
        application_id="ASH-TEST-001",
        sector=Sector.FOOD_PROCESSING,
        requested_amount_inr=Decimal("800000"),
        requested_tenor_months=24,
    )

    state = {
        "application_id": "ASH-TEST-001",
        "loan_application": application,
    }

    result = document_evidence_node(
        state,
        document_rag=rag,
    )

    assert len(rag.queries) == 1

    query = rag.queries[0]

    assert "Sector: Food Processing" in query
    assert "800000" in query
    assert "24 months" in query

    assert result["document_rag_query"] == query
    assert result["document_rag_abstained"] is abstained

    answer = result["document_answer"]

    assert answer.abstained is abstained

    if abstained:
        assert result["document_citations"] == []
    else:
        assert len(result["document_citations"]) == 1

        citation = result["document_citations"][0]

        assert citation["chunk_id"] == "chunk-001"
        assert citation["source_id"] == "source-001"
        assert citation["document_id"] == "policy-001"

    assert len(result["audit_events"]) == 1

    event = result["audit_events"][0]

    assert event["event_type"] == "document_evidence_retrieved"
    assert event["application_id"] == "ASH-TEST-001"
    assert event["abstained"] is abstained
    assert event["occurred_at"]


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
        )


def complete_financial_snapshot():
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


def risk_scoring_state(*, snapshot=None, rag_abstained=False):
    application = SimpleNamespace(
        application_id="ASH-TEST-001",
        applicant_id="ASH-A-00000",
        sector=Sector.FOOD_PROCESSING,
        requested_amount_inr=Decimal("800000"),
        requested_tenor_months=24,
    )

    document_answer = SimpleNamespace(
        answer="Retrieved underwriting policy context.",
        abstained=rag_abstained,
    )

    return {
        "loan_application": application,
        "financial_snapshot": snapshot or complete_financial_snapshot(),
        "owner_id": "test-owner",
        "thread_id": "test-thread-001",
        "statement_start_month": "2025-02",
        "statement_end_month": "2026-07",
        "document_answer": document_answer,
        "document_rag_abstained": rag_abstained,
    }


def test_risk_scoring_node_builds_request_and_runs_underwriting():
    session = FakeUnderwritingSession()
    state = risk_scoring_state()

    result = risk_scoring_node(
        state,
        underwriting_session=session,
    )

    assert len(session.calls) == 1

    call = session.calls[0]
    request = call["request"]

    assert request.applicant_id == "ASH-A-00000"
    assert request.sector == Sector.FOOD_PROCESSING
    assert request.requested_amount_inr == Decimal("800000")
    assert request.requested_tenor_months == 24

    assert request.annual_revenue_inr == Decimal("9000000")
    assert request.ebitda_inr == Decimal("2000000")

    assert request.statement_start_month == "2025-02"
    assert request.statement_end_month == "2026-07"

    assert call["owner_id"] == "test-owner"
    assert call["thread_id"] == "test-thread-001"

    assert call["retrieved_policy_context"] is state["document_answer"]

    assert result["risk_level"] == "low"
    assert result["requires_human_review"] is False
    assert result["evidence_complete"] is True

    assert len(result["audit_events"]) == 1

    event = result["audit_events"][0]
    assert event["event_type"] == "risk_assessment_completed"
    assert event["application_id"] == "ASH-TEST-001"
    assert event["risk_level"] == "low"


def test_risk_scoring_node_assesses_incomplete_financial_snapshot():
    snapshot = complete_financial_snapshot().model_copy(
        update={"annual_revenue_inr": None}
    )
    session = FakeUnderwritingSession()

    result = risk_scoring_node(
        risk_scoring_state(snapshot=snapshot),
        underwriting_session=session,
    )

    assert len(session.calls) == 1
    assert session.calls[0]["request"].annual_revenue_inr is None

    assert result["risk_level"] == "low"
    assert result["requires_human_review"] is True
    assert result["evidence_complete"] is False

    assert "annual_revenue_inr" in result["missing_financial_fields"]

    event = result["audit_events"][0]
    assert event["event_type"] == "risk_assessment_completed"
    assert "annual_revenue_inr" in event["missing_financial_fields"]


def test_risk_scoring_node_does_not_pass_abstained_rag_context():
    session = FakeUnderwritingSession()
    state = risk_scoring_state(rag_abstained=True)

    risk_scoring_node(
        state,
        underwriting_session=session,
    )

    assert len(session.calls) == 1
    assert session.calls[0]["retrieved_policy_context"] is None


def test_risk_scoring_node_requires_explicit_statement_period():
    session = FakeUnderwritingSession()
    state = risk_scoring_state()
    state.pop("statement_start_month")

    with pytest.raises(KeyError, match="statement_start_month"):
        risk_scoring_node(
            state,
            underwriting_session=session,
        )

    assert session.calls == []


def test_risk_scoring_node_marks_medium_risk_for_review():
    session = FakeUnderwritingSession(risk_level="medium")

    result = risk_scoring_node(
        risk_scoring_state(),
        underwriting_session=session,
    )

    assert len(session.calls) == 1
    assert result["risk_level"] == "medium"
    assert result["requires_human_review"] is True


def passing_policy_check():
    return RuleEvaluation(
        rule_id="DSCR",
        status="pass",
        observed_value="1.8",
        threshold="1.25",
        source="underwriting_policy",
        explanation="The observed value meets the policy threshold.",
    )


def failing_policy_check():
    return RuleEvaluation(
        rule_id="DSCR",
        status="fail",
        observed_value="0.8",
        threshold="1.25",
        source="underwriting_policy",
        explanation="The observed value is below the policy threshold.",
        decision_effect="hard_decline",
    )


def routing_state(**overrides):
    return {
        "application_id": "ASH-TEST-001",
        "requested_amount_inr": Decimal("800000"),
        "policy_checks": [passing_policy_check()],
        "evidence_complete": True,
        "document_rag_abstained": False,
        "risk_level": "low",
        "requires_human_review": False,
        "requires_human_signoff": False,
        **overrides,
    }


def test_route_node_injects_policy_limits_and_records_auto_approval():
    policies = load_policy_bundle()
    state = routing_state()

    result = route_node(state, policies=policies)

    assert result["auto_approval_limit_inr"] == Decimal("1000000")
    assert result["named_signatory_threshold_inr"] == Decimal("5000000")

    assert result["route"] == "auto_approve"
    assert result["routing_decision"].reason_code == "ELIGIBLE_WITHIN_AUTO_LIMIT"

    event = result["audit_events"][0]
    assert event["event_type"] == "routing_decided"
    assert event["application_id"] == "ASH-TEST-001"
    assert event["route"] == "auto_approve"
    assert event["reason_code"] == "ELIGIBLE_WITHIN_AUTO_LIMIT"
    assert event["occurred_at"]


def test_route_node_declines_deterministic_policy_failure():
    result = route_node(
        routing_state(policy_checks=[failing_policy_check()]),
        policies=load_policy_bundle(),
    )

    assert result["route"] == "decline"
    assert (
        result["routing_decision"].reason_code == "AUTOMATIC_DECLINE_REQUIRES_SIGNOFF"
    )


def test_route_node_requires_review_for_incomplete_evidence():
    result = route_node(
        routing_state(evidence_complete=False),
        policies=load_policy_bundle(),
    )

    assert result["route"] == "human_review"
    assert result["routing_decision"].reason_code == "EVIDENCE_INCOMPLETE"


def test_route_node_requires_review_above_auto_approval_limit():
    result = route_node(
        routing_state(requested_amount_inr=Decimal("1500000")),
        policies=load_policy_bundle(),
    )

    assert result["route"] == "human_review"
    assert result["routing_decision"].reason_code == "ABOVE_AUTO_APPROVAL_LIMIT"


def test_route_node_does_not_mutate_input_state():
    policies = load_policy_bundle()
    state = routing_state()

    original_keys = set(state)

    result = route_node(state, policies=policies)

    assert set(state) == original_keys
    assert "auto_approval_limit_inr" not in state
    assert "named_signatory_threshold_inr" not in state
    assert result["auto_approval_limit_inr"] == policies.limits.auto_approve_limit_inr


def test_declined_node_sets_terminal_status_and_audit_event():
    result = declined_node(
        {
            "application_id": "ASH-TEST-001",
        }
    )

    assert result["terminal_status"] == "declined"

    event = result["audit_events"][0]
    assert event["event_type"] == "application_declined"
    assert event["application_id"] == "ASH-TEST-001"
    assert event["occurred_at"]


def test_auto_approval_candidate_node_does_not_claim_actual_approval():
    decision = RoutingDecision(
        route="auto_approve",
        reason_code="ELIGIBLE_WITHIN_AUTO_LIMIT",
        reason="All deterministic checks passed.",
    )

    result = auto_approval_candidate_node(
        {
            "application_id": "ASH-TEST-001",
            "routing_decision": decision,
        }
    )

    assert result["terminal_status"] == "auto_approval_candidate"
    assert result["terminal_status"] != "approved"

    event = result["audit_events"][0]
    assert event["event_type"] == "auto_approval_route_selected"
    assert event["application_id"] == "ASH-TEST-001"
    assert event["reason_code"] == "ELIGIBLE_WITHIN_AUTO_LIMIT"


@pytest.mark.parametrize(
    ("route", "expected_node"),
    [
        ("decline", "human_review"),
        ("human_review", "human_review"),
        ("auto_approve", "auto_approval_candidate"),
    ],
)
def test_select_route_maps_every_route(route, expected_node):
    decision = RoutingDecision(
        route=route,
        reason_code="TEST",
        reason="Test routing decision.",
    )

    assert select_route({"route": route, "routing_decision": decision}) == expected_node
