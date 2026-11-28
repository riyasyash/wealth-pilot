from app.observability import tracing


def test_tracing_is_disabled_without_credentials(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)

    assert tracing.tracing_enabled() is False


def test_observation_is_noop_without_credentials(monkeypatch):
    monkeypatch.setattr(
        tracing,
        "tracing_enabled",
        lambda: False,
    )

    with tracing.start_observation(name="test-operation") as span:
        assert span is None


def test_underwriting_trace_is_noop_without_credentials(monkeypatch):
    monkeypatch.setattr(
        tracing,
        "tracing_enabled",
        lambda: False,
    )

    with tracing.underwriting_trace(
        thread_id="test-session-001",
        user_id="test-user-001",
    ) as root:
        assert root is None


def test_pseudonymize_is_deterministic():
    first = tracing.pseudonymize("user-001")
    second = tracing.pseudonymize("user-001")

    assert first == second
    assert first != "user-001"
    assert len(first) == 24


def test_traced_node_preserves_node_result(monkeypatch):
    monkeypatch.setattr(
        tracing,
        "tracing_enabled",
        lambda: False,
    )

    def sample_node(state):
        return {"result": state["value"] * 2}

    wrapped = tracing.traced_node("sample", sample_node)

    assert wrapped({"value": 5}) == {"result": 10}


def test_flush_tracing_flushes_enabled_client(monkeypatch):
    class FakeClient:
        def __init__(self):
            self.flush_calls = 0

        def flush(self):
            self.flush_calls += 1

    client = FakeClient()

    monkeypatch.setattr(
        tracing,
        "tracing_enabled",
        lambda: True,
    )
    monkeypatch.setattr(
        tracing,
        "get_client",
        lambda: client,
    )

    tracing.flush_tracing()

    assert client.flush_calls == 1


def test_flush_tracing_is_noop_when_disabled(monkeypatch):
    monkeypatch.setattr(
        tracing,
        "tracing_enabled",
        lambda: False,
    )

    tracing.flush_tracing()


def test_trace_id_for_thread_uses_seeded_langfuse_id(monkeypatch):
    calls = []

    def fake_create_trace_id(*, seed):
        calls.append(seed)
        return "trace-id-for-test"

    monkeypatch.setattr(
        tracing.Langfuse,
        "create_trace_id",
        fake_create_trace_id,
    )

    assert tracing.trace_id_for_thread("session-001") == "trace-id-for-test"
    assert calls == ["session-001"]

