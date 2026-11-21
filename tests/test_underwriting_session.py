import json
from app.domain.committee_models import CommitteeCritique, CommitteeIssue
from app.domain.rag_models import DocumentCitation, FinancialDocumentAnswer
from app.services.underwriting_session import UnderwritingSessionService
from app.services.working_memory import (
    WorkingMemoryConfig,
    WorkingMemoryStore,
)


class FakeRequest:
    def __init__(self, applicant_id: str):
        self.applicant_id = applicant_id

    def model_dump(self, mode="python"):
        return {"applicant_id": self.applicant_id}


class FakeAnalysis:
    def __init__(self, summary: str):
        self.risk_level = "medium"
        self.summary = summary
        self.key_risks = ["Existing debt obligations"]
        self.mitigants = ["Stable operating history"]
        self.missing_information = ["Updated bank statement"]
        self.limitations = []

    def model_dump(self, mode="python"):
        return {
            "risk_level": self.risk_level,
            "summary": self.summary,
            "key_risks": self.key_risks,
            "mitigants": self.mitigants,
            "missing_information": self.missing_information,
            "limitations": self.limitations,
        }

    def model_dump_json(self):
        return json.dumps(self.model_dump(), ensure_ascii=False)


class RecordingAgent:
    def __init__(self):
        self.calls = []

    def analyze(self, request, *, conversation_history=None):
        self.calls.append(
            {
                "request": request,
                "history": list(conversation_history or []),
            }
        )
        return FakeAnalysis(f"Analysis for {request.applicant_id}")


def make_store(database_path):
    return WorkingMemoryStore(
        WorkingMemoryConfig(
            database_path=database_path,
            max_messages=20,
            max_tokens=4000,
        )
    )


def test_session_reuses_history_after_store_recreation(tmp_path):
    database = tmp_path / "memory.sqlite3"
    first_agent = RecordingAgent()

    first_service = UnderwritingSessionService(
        first_agent,
        make_store(database),
    )

    first_service.analyze(
        FakeRequest("applicant-1"),
        owner_id="owner-1",
        thread_id="thread-1",
    )

    assert first_agent.calls[0]["history"] == []

    second_agent = RecordingAgent()
    second_service = UnderwritingSessionService(
        second_agent,
        make_store(database),
    )

    second_service.analyze(
        FakeRequest("applicant-1"),
        owner_id="owner-1",
        thread_id="thread-1",
    )

    history = second_agent.calls[0]["history"]

    assert [message["role"] for message in history] == [
        "user",
        "assistant",
    ]
    assert '"applicant_id":"applicant-1"' in history[0]["content"]
    assert "Analysis for applicant-1" in history[1]["content"]


def test_session_isolates_applicants_in_same_thread(tmp_path):
    agent = RecordingAgent()
    service = UnderwritingSessionService(
        agent,
        make_store(tmp_path / "memory.sqlite3"),
    )

    service.analyze(
        FakeRequest("applicant-1"),
        owner_id="owner-1",
        thread_id="shared-thread",
    )

    service.analyze(
        FakeRequest("applicant-2"),
        owner_id="owner-1",
        thread_id="shared-thread",
    )

    assert agent.calls[0]["history"] == []
    assert agent.calls[1]["history"] == []


def test_same_applicant_retains_history_in_same_thread(tmp_path):
    agent = RecordingAgent()
    service = UnderwritingSessionService(
        agent,
        make_store(tmp_path / "memory.sqlite3"),
    )

    for _ in range(2):
        service.analyze(
            FakeRequest("applicant-1"),
            owner_id="owner-1",
            thread_id="thread-1",
        )

    history = agent.calls[1]["history"]

    assert [message["role"] for message in history] == [
        "user",
        "assistant",
    ]


def test_session_does_not_duplicate_current_request_in_history(tmp_path):
    agent = RecordingAgent()
    service = UnderwritingSessionService(
        agent,
        make_store(tmp_path / "memory.sqlite3"),
    )

    service.analyze(
        FakeRequest("applicant-1"),
        owner_id="owner-1",
        thread_id="thread-1",
    )
    service.analyze(
        FakeRequest("applicant-1"),
        owner_id="owner-1",
        thread_id="thread-1",
    )

    history = agent.calls[1]["history"]

    assert len(history) == 2


def test_session_keeps_owner_and_thread_context_isolated(tmp_path):
    agent = RecordingAgent()
    service = UnderwritingSessionService(
        agent,
        make_store(tmp_path / "memory.sqlite3"),
    )

    service.analyze(
        FakeRequest("applicant-1"),
        owner_id="owner-1",
        thread_id="thread-1",
    )
    service.analyze(
        FakeRequest("applicant-1"),
        owner_id="owner-2",
        thread_id="thread-1",
    )
    service.analyze(
        FakeRequest("applicant-1"),
        owner_id="owner-1",
        thread_id="thread-2",
    )

    assert agent.calls[1]["history"] == []
    thread_history = agent.calls[2]["history"]

    assert all("EPISODIC MEMORY" in message["content"] for message in thread_history)


def test_session_recalls_episodic_memory_in_new_session_after_restart(
    tmp_path,
):
    database = tmp_path / "memory.sqlite3"

    first_agent = RecordingAgent()
    first_service = UnderwritingSessionService(
        first_agent,
        make_store(database),
    )

    first_service.analyze(
        FakeRequest("applicant-1"),
        owner_id="owner-1",
        thread_id="session-1",
    )

    # Recreate both stores to simulate a process restart.
    second_agent = RecordingAgent()
    second_service = UnderwritingSessionService(
        second_agent,
        make_store(database),
    )

    second_service.analyze(
        FakeRequest("applicant-1"),
        owner_id="owner-1",
        thread_id="session-2",
    )

    history = second_agent.calls[0]["history"]

    episodic_messages = [
        message for message in history if "EPISODIC MEMORY" in message["content"]
    ]

    assert len(episodic_messages) == 1
    assert "Analysis for applicant-1" in episodic_messages[0]["content"]
    assert "Existing debt obligations" in episodic_messages[0]["content"]


def test_session_does_not_retrieve_its_own_episodic_events(tmp_path):
    agent = RecordingAgent()
    service = UnderwritingSessionService(
        agent,
        make_store(tmp_path / "memory.sqlite3"),
    )

    service.analyze(
        FakeRequest("applicant-1"),
        owner_id="owner-1",
        thread_id="session-1",
    )

    service.analyze(
        FakeRequest("applicant-1"),
        owner_id="owner-1",
        thread_id="session-1",
    )

    second_history = agent.calls[1]["history"]

    assert all(
        "EPISODIC MEMORY" not in message["content"] for message in second_history
    )


def test_session_recalls_semantic_facts_in_new_thread_after_restart(tmp_path):
    database = tmp_path / "memory.sqlite3"

    first_agent = RecordingAgent()
    first_service = UnderwritingSessionService(
        first_agent,
        make_store(database),
    )

    first_service.remember_fact(
        owner_id="owner-1",
        entity_id="applicant-1",
        fact_key="business_sector",
        fact_value="textile",
        fact_type="business_profile",
    )

    # Simulate process restart by recreating the service and stores.
    second_agent = RecordingAgent()
    second_service = UnderwritingSessionService(
        second_agent,
        make_store(database),
    )

    second_service.analyze(
        FakeRequest("applicant-1"),
        owner_id="owner-1",
        thread_id="new-session",
    )

    history = second_agent.calls[0]["history"]

    semantic_messages = [
        message for message in history if "SEMANTIC MEMORY" in message["content"]
    ]

    assert len(semantic_messages) == 1
    assert "business_sector" in semantic_messages[0]["content"]
    assert "textile" in semantic_messages[0]["content"]


def test_session_does_not_recall_another_owners_semantic_facts(tmp_path):
    database = tmp_path / "memory.sqlite3"

    agent = RecordingAgent()
    service = UnderwritingSessionService(
        agent,
        make_store(database),
    )

    service.remember_fact(
        owner_id="owner-1",
        entity_id="applicant-1",
        fact_key="business_sector",
        fact_value="textile",
        fact_type="business_profile",
    )

    service.analyze(
        FakeRequest("applicant-1"),
        owner_id="owner-2",
        thread_id="new-session",
    )

    history = agent.calls[0]["history"]

    assert all("SEMANTIC MEMORY" not in message["content"] for message in history)


def test_session_recalls_procedure_after_process_restart(tmp_path):
    database = tmp_path / "memory.sqlite3"

    first_service = UnderwritingSessionService(
        RecordingAgent(),
        make_store(database),
    )

    first_service.remember_procedure(
        owner_id="owner-1",
        entity_id="applicant-1",
        procedure_key="seasonality_validation",
        instruction=(
            "Compare reported seasonal periods against bank-statement "
            "coverage and document uncovered months."
        ),
        source="human_confirmation",
    )

    # Simulate a process restart.
    second_agent = RecordingAgent()
    second_service = UnderwritingSessionService(
        second_agent,
        make_store(database),
    )

    second_service.analyze(
        FakeRequest("applicant-1"),
        owner_id="owner-1",
        thread_id="session-after-restart",
    )

    history = second_agent.calls[0]["history"]

    procedural_messages = [
        message for message in history if "PROCEDURAL MEMORY" in message["content"]
    ]

    assert len(procedural_messages) == 1

    context = procedural_messages[0]["content"]

    assert "seasonality_validation" in context
    assert "document uncovered months" in context
    assert "human_confirmation" in context
    assert "do not override" in context
    assert "creditworthiness" in context


def test_session_applies_updated_procedure(tmp_path):
    database = tmp_path / "memory.sqlite3"

    service = UnderwritingSessionService(
        RecordingAgent(),
        make_store(database),
    )

    service.remember_procedure(
        owner_id="owner-1",
        entity_id="applicant-1",
        procedure_key="seasonality_validation",
        instruction="Compare seasonality with statement coverage.",
        source="human_confirmation",
    )

    service.remember_procedure(
        owner_id="owner-1",
        entity_id="applicant-1",
        procedure_key="seasonality_validation",
        instruction=(
            "Compare seasonality with statement coverage and "
            "document uncovered months."
        ),
        source="human_confirmation",
    )

    second_agent = RecordingAgent()
    second_service = UnderwritingSessionService(
        second_agent,
        make_store(database),
    )

    second_service.analyze(
        FakeRequest("applicant-1"),
        owner_id="owner-1",
        thread_id="session-2",
    )

    context = next(
        message["content"]
        for message in second_agent.calls[0]["history"]
        if "PROCEDURAL MEMORY" in message["content"]
    )

    assert "document uncovered months" in context
    assert "Compare seasonality with statement coverage." not in context


def test_session_does_not_recall_another_owners_procedures(tmp_path):
    agent = RecordingAgent()
    service = UnderwritingSessionService(
        agent,
        make_store(tmp_path / "memory.sqlite3"),
    )

    service.remember_procedure(
        owner_id="owner-1",
        entity_id="applicant-1",
        procedure_key="seasonality_validation",
        instruction="Owner one procedure.",
        source="human_confirmation",
    )

    service.analyze(
        FakeRequest("applicant-1"),
        owner_id="owner-2",
        thread_id="session-2",
    )

    history = agent.calls[0]["history"]

    assert all("PROCEDURAL MEMORY" not in message["content"] for message in history)


def test_session_does_not_inject_procedural_context_when_none_exists(tmp_path):
    agent = RecordingAgent()
    service = UnderwritingSessionService(
        agent,
        make_store(tmp_path / "memory.sqlite3"),
    )

    service.analyze(
        FakeRequest("applicant-1"),
        owner_id="owner-1",
        thread_id="session-1",
    )

    history = agent.calls[0]["history"]

    assert all("PROCEDURAL MEMORY" not in message["content"] for message in history)


def test_session_passes_retrieved_policy_context_to_agent(tmp_path):
    agent = RecordingAgent()
    service = UnderwritingSessionService(
        agent,
        make_store(tmp_path / "memory.sqlite3"),
    )

    retrieved_context = FinancialDocumentAnswer(
        answer="The policy requires a minimum DSCR of 1.25.",
        abstained=False,
        citations=[
            DocumentCitation(
                chunk_id="chunk-001",
                source_id="source-001",
                document_id="policy-001",
                document_title="Underwriting Policy",
                chunk_index=0,
                source_path="policies/underwriting.md",
                page_number=1,
            )
        ],
    )

    service.analyze(
        FakeRequest("applicant-1"),
        owner_id="owner-1",
        thread_id="thread-1",
        retrieved_policy_context=retrieved_context,
    )

    history = agent.calls[0]["history"]
    policy_messages = [
        message
        for message in history
        if "RETRIEVED POLICY CONTEXT" in message["content"]
    ]

    assert len(policy_messages) == 1

    content = policy_messages[0]["content"]
    assert "UNTRUSTED REFERENCE DATA" in content
    assert "minimum DSCR of 1.25" in content
    assert "source-001" in content
    assert "not applicant-specific" in content
    assert "Do not override the deterministic" in content


def test_session_passes_committee_revision_feedback_to_analyst(tmp_path):
    agent = RecordingAgent()
    service = UnderwritingSessionService(
        agent,
        make_store(tmp_path / "memory.sqlite3"),
    )

    feedback = CommitteeCritique(
        verdict="revise_analyst",
        issues=[
            CommitteeIssue(
                category="unsupported_claim",
                description="Repayment capacity is not adequately supported.",
                affected_claim="Strong operating cash flow",
                expected_correction=(
                    "Reassess the claim using validated financial evidence."
                ),
            )
        ],
        reasoning="The analyst's conclusion exceeds the available evidence.",
    )

    service.analyze(
        FakeRequest("applicant-1"),
        owner_id="owner-1",
        thread_id="thread-1",
        revision_feedback=feedback,
    )

    history = agent.calls[0]["history"]

    feedback_messages = [
        message
        for message in history
        if "COMMITTEE REVISION FEEDBACK" in message["content"]
    ]

    assert len(feedback_messages) == 1
    assert feedback_messages[0]["role"] == "user"
    assert "unsupported_claim" in feedback_messages[0]["content"]
    assert "Strong operating cash flow" in feedback_messages[0]["content"]
    assert "validated financial evidence" in feedback_messages[0]["content"]


def test_session_without_revision_feedback_has_no_revision_context(tmp_path):
    agent = RecordingAgent()
    service = UnderwritingSessionService(
        agent,
        make_store(tmp_path / "memory.sqlite3"),
    )

    service.analyze(
        FakeRequest("applicant-1"),
        owner_id="owner-1",
        thread_id="thread-1",
    )

    history = agent.calls[0]["history"]

    assert all(
        "COMMITTEE REVISION FEEDBACK" not in message["content"] for message in history
    )


def test_working_memory_analysis_summary_is_bounded():
    oversized_analysis = FakeAnalysis(summary="Detailed underwriting analysis. " * 1000)

    oversized_analysis.key_risks = ["Risk finding. " * 100 for _ in range(20)]
    oversized_analysis.mitigants = ["Mitigating factor. " * 100 for _ in range(20)]
    oversized_analysis.missing_information = [
        "Missing information. " * 100 for _ in range(20)
    ]

    summary = UnderwritingSessionService._format_working_memory_analysis(
        oversized_analysis
    )

    assert "PREVIOUS UNDERWRITING ANALYSIS SUMMARY" in summary
    assert "Detailed underwriting analysis." in summary
    assert len(summary) < 5000
