from datetime import datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
import subprocess
import sys

from app.services.reviewer_authorization import ReviewerAuthorizationService
import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.domain.committee_models import (
    CommitteeCritique,
    ComplianceReview,
    RiskReview,
)
from app.domain.evidence_models import EvidenceSufficiency
from app.domain.models import (
    ExtractedFinancialSnapshot,
    ExtractionMetadata,
    IntakeChannel,
    IntakeResult,
    LoanApplication,
    Sector,
)
from app.domain.policy_models import RuleEvaluation
from app.domain.underwriting_models import EvidenceItem, ReviewerPrincipal, RiskAnalysis
from app.graphs.underwriting import (
    build_underwriting_graph,
    invoke_underwriting_graph,
    resume_underwriting_graph,
)
from app.policies.loader import load_approval_authorities, load_policy_bundle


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


def graph_input(thread_id="committee-thread-001"):
    return {
        "application_text": ("Example Foods requests INR 800000 for working capital."),
        "application_id": "ASH-TEST-001",
        "applicant_id": "ASH-A-00000",
        "channel": IntakeChannel.WEB_FORM,
        "owner_id": "test-owner",
        "thread_id": thread_id,
        "statement_start_month": "2025-02",
        "statement_end_month": "2026-07",
    }


def evidence(call_id):
    return EvidenceItem(
        tool_name="calculate_dscr",
        tool_call_id=call_id,
        source="dscr",
        finding=f"dscr = {call_id}",
    )


def evidence_sufficiency():
    return EvidenceSufficiency(
        status="sufficient",
        bureau_report_available=True,
        bank_statement_coverage_status="complete",
        requested_month_count=18,
        available_month_count=18,
        coverage_pct=Decimal("100"),
    )


def analysis(
    *,
    call_id="analysis-call-1",
    risk_level="low",
    missing_information=None,
):
    return RiskAnalysis(
        risk_level=risk_level,
        summary="Test underwriting assessment.",
        key_risks=[],
        mitigants=["Stable operating history."],
        missing_information=missing_information or [],
        evidence=[evidence(call_id)],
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
        evidence_sufficiency=evidence_sufficiency(),
    )


class FakeIntakeAgent:
    def __init__(self, snapshot=None):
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
    def __init__(self):
        self.calls = []

    def answer(self, query):
        self.calls.append(query)

        from app.domain.rag_models import FinancialDocumentAnswer

        return FinancialDocumentAnswer(
            answer="Relevant underwriting policy evidence was retrieved.",
            abstained=False,
            citations=[],
        )


class FakeUnderwritingSession:
    def __init__(
        self,
        analyses=None,
        *,
        failure=None,
        failure_on_call=None,
    ):
        self.analyses = list(analyses or [analysis()])
        self.failure = failure
        self.failure_on_call = failure_on_call
        self.calls = []

    def analyze(
        self,
        request,
        *,
        owner_id,
        thread_id,
        retrieved_policy_context=None,
        revision_feedback=None,
    ):
        self.calls.append(
            {
                "request": request,
                "owner_id": owner_id,
                "thread_id": thread_id,
                "retrieved_policy_context": retrieved_policy_context,
                "revision_feedback": revision_feedback,
            }
        )

        if self.failure is not None and (
            self.failure_on_call is None or len(self.calls) == self.failure_on_call
        ):
            raise self.failure

        if not self.analyses:
            raise AssertionError("Unexpected Analyst invocation")

        return self.analyses.pop(0)


class FakeRiskReviewer:
    def __init__(self, *, status="pass", failure=None):
        self.status = status
        self.failure = failure
        self.calls = []

    def review(self, *, financial_snapshot, risk_analysis):
        self.calls.append(
            {
                "financial_snapshot": financial_snapshot,
                "risk_analysis": risk_analysis,
            }
        )

        if self.failure is not None:
            raise self.failure

        return RiskReview(
            status=self.status,
            assessment="Independent risk review completed.",
        )


class FakeComplianceReviewer:
    def __init__(self, *, status="pass", failure=None):
        self.status = status
        self.failure = failure
        self.calls = []

    def review(self, *, risk_analysis, retrieved_policy_context=None):
        self.calls.append(
            {
                "risk_analysis": risk_analysis,
                "retrieved_policy_context": retrieved_policy_context,
            }
        )

        if self.failure is not None:
            raise self.failure

        return ComplianceReview(
            status=self.status,
            assessment="Independent compliance review completed.",
        )


class FakeCommitteeCritic:
    def __init__(self, verdicts=None, *, failure=None):
        self.verdicts = list(verdicts or ["accept"])
        self.failure = failure
        self.calls = []

    def review(
        self,
        *,
        analyst_assessment,
        risk_review,
        compliance_review,
        validated_evidence,
    ):
        self.calls.append(
            {
                "analyst_assessment": analyst_assessment,
                "risk_review": risk_review,
                "compliance_review": compliance_review,
                "validated_evidence": list(validated_evidence),
            }
        )

        if self.failure is not None:
            raise self.failure

        if not self.verdicts:
            raise AssertionError("Unexpected critic invocation: no verdict remains")

        verdict = self.verdicts.pop(0)

        return CommitteeCritique(
            verdict=verdict,
            issues=[],
            reasoning=f"Test critic verdict: {verdict}",
        )


def build_committee_graph(
    *,
    snapshot=None,
    analyses=None,
    verdicts=None,
    risk_status="pass",
    compliance_status="pass",
    risk_failure=None,
    compliance_failure=None,
    critic_failure=None,
    session_failure=None,
    session_failure_on_call=None,
    max_revisions=2,
):
    intake = FakeIntakeAgent(snapshot=snapshot)
    rag = FakeDocumentRAG()

    session = FakeUnderwritingSession(
        analyses=analyses,
        failure=session_failure,
        failure_on_call=session_failure_on_call,
    )

    risk_reviewer = FakeRiskReviewer(
        status=risk_status,
        failure=risk_failure,
    )
    compliance_reviewer = FakeComplianceReviewer(
        status=compliance_status,
        failure=compliance_failure,
    )
    critic = FakeCommitteeCritic(
        verdicts=verdicts,
        failure=critic_failure,
    )

    graph = build_underwriting_graph(
        intake_agent=intake,
        document_rag=rag,
        underwriting_session=session,
        policies=load_policy_bundle(),
        risk_reviewer=risk_reviewer,
        compliance_reviewer=compliance_reviewer,
        committee_critic=critic,
        max_committee_revisions=max_revisions,
        checkpointer=InMemorySaver(),
    )

    return (
        graph,
        intake,
        rag,
        session,
        risk_reviewer,
        compliance_reviewer,
        critic,
    )


def test_committee_acceptance_continues_to_deterministic_routing():
    (
        graph,
        intake,
        rag,
        session,
        risk_reviewer,
        compliance_reviewer,
        critic,
    ) = build_committee_graph()

    result = invoke_underwriting_graph(graph, graph_input())

    assert len(intake.calls) == 1
    assert len(rag.calls) == 1
    assert len(session.calls) == 1

    assert len(risk_reviewer.calls) == 1
    assert len(compliance_reviewer.calls) == 1
    assert len(critic.calls) == 1

    assert critic.calls[0]["analyst_assessment"].risk_level == "low"
    assert result["committee_critique"].verdict == "accept"
    assert result["committee_routing_decision"].route == "continue"

    # Acceptance is not a lending decision. The existing policy router
    # still determines the final application route.
    assert result["route"] == "auto_approve"
    assert result["terminal_status"] == "auto_approval_candidate"


def test_critic_revision_reinvokes_analyst_and_full_committee():
    first_analysis = analysis(call_id="analysis-call-1")
    revised_analysis = analysis(call_id="analysis-call-2")

    (
        graph,
        _,
        _,
        session,
        risk_reviewer,
        compliance_reviewer,
        critic,
    ) = build_committee_graph(
        analyses=[first_analysis, revised_analysis],
        verdicts=["revise_analyst", "accept"],
    )

    result = invoke_underwriting_graph(graph, graph_input())

    assert len(session.calls) == 2
    assert len(risk_reviewer.calls) == 2
    assert len(compliance_reviewer.calls) == 2
    assert len(critic.calls) == 2

    # The revision receives the critic's validated feedback.
    assert session.calls[0]["revision_feedback"] is None
    assert isinstance(
        session.calls[1]["revision_feedback"],
        CommitteeCritique,
    )

    # The revision is assessed using the new Analyst output.
    assert (
        risk_reviewer.calls[1]["risk_analysis"].evidence[0].tool_call_id
        == "analysis-call-2"
    )

    # The critic receives the new evidence manifest, not stale evidence.
    assert critic.calls[1]["validated_evidence"][0].tool_call_id == "analysis-call-2"

    assert result["committee_revision_count"] == 1
    assert result["committee_critique"].verdict == "accept"
    assert result["route"] == "auto_approve"


def test_revision_limit_escalates_without_an_extra_analyst_call():
    analyses = [
        analysis(call_id="analysis-call-1"),
        analysis(call_id="analysis-call-2"),
        analysis(call_id="analysis-call-3"),
    ]

    (
        graph,
        _,
        _,
        session,
        risk_reviewer,
        compliance_reviewer,
        critic,
    ) = build_committee_graph(
        analyses=analyses,
        verdicts=[
            "revise_analyst",
            "revise_analyst",
            "revise_analyst",
        ],
        max_revisions=2,
    )

    result = invoke_underwriting_graph(graph, graph_input())

    # Initial analysis plus exactly two revisions.
    assert len(session.calls) == 3
    assert len(risk_reviewer.calls) == 3
    assert len(compliance_reviewer.calls) == 3
    assert len(critic.calls) == 3

    assert result["committee_revision_count"] == 2
    assert result["committee_routing_decision"].route == "human_review"
    assert result["committee_routing_decision"].reason_code == "revision_limit_reached"

    assert result["route"] == "human_review"
    assert "__interrupt__" in result

    snapshot = graph.get_state(
        {
            "configurable": {
                "thread_id": "committee-thread-001",
            }
        }
    )

    assert snapshot.next == ("human_review",)


def test_critic_escalation_enters_existing_human_review_interrupt():
    (
        graph,
        _,
        _,
        session,
        _,
        _,
        critic,
    ) = build_committee_graph(
        verdicts=["escalate"],
    )

    result = invoke_underwriting_graph(graph, graph_input())

    assert len(session.calls) == 1
    assert len(critic.calls) == 1

    assert result["committee_routing_decision"].route == "human_review"
    assert result["route"] == "human_review"
    assert "__interrupt__" in result

    snapshot = graph.get_state(
        {
            "configurable": {
                "thread_id": "committee-thread-001",
            }
        }
    )

    assert snapshot.next == ("human_review",)


def test_incomplete_financial_snapshot_bypasses_committee():
    incomplete = complete_snapshot().model_copy(update={"annual_revenue_inr": None})

    (
        graph,
        _,
        _,
        session,
        risk_reviewer,
        compliance_reviewer,
        critic,
    ) = build_committee_graph(
        snapshot=incomplete,
    )

    result = invoke_underwriting_graph(graph, graph_input())

    # Analyst evaluates the available evidence.
    assert len(session.calls) == 1
    assert session.calls[0]["request"].annual_revenue_inr is None

    # Committee reviewers must not assess incomplete financial evidence.
    assert risk_reviewer.calls == []
    assert compliance_reviewer.calls == []
    assert critic.calls == []

    assert "annual_revenue_inr" in result["missing_financial_fields"]
    assert result["evidence_complete"] is False
    assert result["route"] == "human_review"
    assert "__interrupt__" in result

    assert "underwriting_request" in result
    assert "committee_assessment" not in result


def test_revenue_verification_limitation_allows_committee_review_but_not_approval():
    assessment = analysis(
        risk_level="unable_to_assess",
        missing_information=[
            "The available bank statement inflows are not correlated "
            "with declared revenue and cannot be used as verified revenue."
        ],
    ).model_copy(
        update={
            "policy_checks": [
                RuleEvaluation(
                    rule_id="REVENUE_VERIFICATION",
                    status="not_assessable",
                    observed_value=None,
                    threshold="verified revenue required",
                    source="reason_codes.csv, bank_statements.csv",
                    explanation=(
                        "Bank statement inflows cannot establish verified revenue."
                    ),
                )
            ]
        }
    )

    (
        graph,
        _,
        _,
        _,
        risk_reviewer,
        compliance_reviewer,
        critic,
    ) = build_committee_graph(analyses=[assessment])

    result = invoke_underwriting_graph(graph, graph_input())

    # The committee must execute.
    assert len(risk_reviewer.calls) == 1
    assert len(compliance_reviewer.calls) == 1
    assert len(critic.calls) == 1

    assert result["committee_review_ready"] is True
    assert result["requires_human_review"] is True

    # Revenue verification remains unresolved.
    assert result["evidence_complete"] is False

    revenue_check = next(
        check
        for check in result["policy_checks"]
        if check.rule_id == "REVENUE_VERIFICATION"
    )
    assert revenue_check.status == "not_assessable"

    # Committee acceptance cannot override deterministic routing.
    assert result["committee_routing_decision"].route == "continue"
    assert result["route"] == "human_review"
    assert result["routing_decision"].reason_code == "POLICY_CHECKS_INCOMPLETE"
    assert "__interrupt__" in result


@pytest.mark.parametrize(
    "failure_target",
    ["risk_reviewer", "compliance_reviewer", "committee_critic"],
)
def test_committee_agent_failure_fails_closed(failure_target):
    # Map the test parameter to the corresponding dependency argument.
    if failure_target == "risk_reviewer":
        kwargs = {"risk_failure": RuntimeError("Risk reviewer unavailable")}
    elif failure_target == "compliance_reviewer":
        kwargs = {"compliance_failure": RuntimeError("Compliance reviewer unavailable")}
    else:
        kwargs = {"critic_failure": RuntimeError("Critic unavailable")}

    graph, *_ = build_committee_graph(**kwargs)

    with pytest.raises(RuntimeError):
        invoke_underwriting_graph(graph, graph_input())


def test_analyst_revision_failure_does_not_continue_to_routing():
    (
        graph,
        _,
        _,
        session,
        risk,
        compliance,
        critic,
    ) = build_committee_graph(
        analyses=[analysis(call_id="initial-analysis")],
        verdicts=["revise_analyst"],
        session_failure=RuntimeError("Revision failed"),
        session_failure_on_call=2,
    )

    with pytest.raises(RuntimeError, match="Revision failed"):
        invoke_underwriting_graph(graph, graph_input())

    assert len(session.calls) == 2
    assert session.calls[0]["revision_feedback"] is None
    assert isinstance(session.calls[1]["revision_feedback"], CommitteeCritique)

    assert len(risk.calls) == 1
    assert len(compliance.calls) == 1
    assert len(critic.calls) == 1


def test_committee_escalation_resumes_existing_human_review(
    reviewer_authorization_service,
    credit_officer,
):
    (
        graph,
        intake,
        rag,
        session,
        _,
        _,
        critic,
    ) = build_committee_graph(verdicts=["escalate"])

    state = graph_input()
    paused = invoke_underwriting_graph(graph, state)

    assert "__interrupt__" in paused
    assert len(critic.calls) == 1

    result = resume_underwriting_graph(
        graph,
        thread_id=state["thread_id"],
        decision={
            "decision": "approve",
            "reason": "Reviewed the committee escalation and supporting evidence.",
        },
        reviewer=credit_officer,
        authorization_service=reviewer_authorization_service,
    )

    assert result["terminal_status"] == "approved_by_human"

    # Resuming must not rerun the upstream graph.
    assert len(intake.calls) == 1
    assert len(rag.calls) == 1
    assert len(session.calls) == 1
    assert len(critic.calls) == 1


@pytest.fixture
def reviewer_authorization_service():
    return ReviewerAuthorizationService(load_approval_authorities())


@pytest.fixture
def credit_officer():
    return ReviewerPrincipal(
        reviewer_id="credit-reviewer-001",
        authority="Credit Officer",
    )


def test_committee_human_review_survives_cross_process_restart(
    tmp_path,
):
    database = tmp_path / "cross-process-committee.sqlite3"
    thread_id = "cross-process-committee-thread-001"

    worker = (
        Path(__file__).parent / "helpers" / "committee_checkpoint_process_worker.py"
    )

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
        )

        assert completed.returncode == 0, (
            f"Worker action '{action}' failed.\n"
            f"Exit code: {completed.returncode}\n"
            f"STDOUT:\n{completed.stdout}\n"
            f"STDERR:\n{completed.stderr}"
        )

        return json.loads(completed.stdout)

    # Process A: execute the full committee and pause at human review.
    started = run_worker("start")

    assert started["paused"] is True
    assert started["next"] == ["human_review"]
    assert started["application_id"] == "ASH-TEST-001"
    assert started["committee_verdict"] == "escalate"

    assert started["intake_calls"] == 1
    assert started["rag_calls"] == 1
    assert started["analyst_calls"] == 1
    assert started["risk_reviewer_calls"] == 1
    assert started["compliance_reviewer_calls"] == 1
    assert started["critic_calls"] == 1

    # Process A has exited. Process B reopens SQLite and resumes
    # with entirely fresh dependencies.
    resumed = run_worker("resume")

    assert resumed["terminal_status"] == "approved_by_human"
    assert resumed["application_id"] == "ASH-TEST-001"
    assert resumed["next"] == []

    decision = resumed["human_review_decision"]

    assert decision["decision"] == "approve"
    assert decision["reviewer_id"] == ("committee-cross-process-reviewer-001")
    assert decision["authority"] == "Credit Officer"
    assert decision["reason"]
    assert decision["decided_at"]

    assert "human_review_decision_recorded" in (resumed["audit_event_types"])

    # No upstream node or committee agent may execute again during
    # recovery. The saved execution resumes at the interrupted node.
    assert resumed["intake_calls"] == 0
    assert resumed["rag_calls"] == 0
    assert resumed["analyst_calls"] == 0
    assert resumed["risk_reviewer_calls"] == 0
    assert resumed["compliance_reviewer_calls"] == 0
    assert resumed["critic_calls"] == 0
