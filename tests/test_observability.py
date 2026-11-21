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
