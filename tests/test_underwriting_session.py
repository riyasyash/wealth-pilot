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
        self.summary = summary

    def model_dump_json(self):
        return f'{{"summary": "{self.summary}"}}'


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
    assert agent.calls[2]["history"] == []
