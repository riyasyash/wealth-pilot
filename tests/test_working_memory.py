
import pytest

from app.services.working_memory import (
    WorkingMemoryConfig,
    WorkingMemoryStore,
)


@pytest.fixture
def store(tmp_path):
    return WorkingMemoryStore(
        WorkingMemoryConfig(
            database_path=tmp_path / "memory.sqlite3",
            max_messages=20,
            max_tokens=4000,
        )
    )


def test_persists_messages_after_store_recreation(tmp_path):
    database = tmp_path / "memory.sqlite3"

    first_store = WorkingMemoryStore(
        WorkingMemoryConfig(database_path=database)
    )
    first_store.append_message(
        "owner-1", "thread-1", "user", "Assess this application."
    )
    first_store.append_message(
        "owner-1", "thread-1", "assistant", "I will assess the evidence."
    )

    # Simulate a new process creating a new store instance.
    restarted_store = WorkingMemoryStore(
        WorkingMemoryConfig(database_path=database)
    )

    context = restarted_store.get_context("owner-1", "thread-1")

    assert [message.role for message in context] == [
        "user",
        "assistant",
    ]
    assert context[0].content == "Assess this application."


def test_isolates_threads(store):
    store.append_message("owner-1", "thread-1", "user", "Thread one")
    store.append_message("owner-1", "thread-2", "user", "Thread two")

    context = store.get_context("owner-1", "thread-1")

    assert len(context) == 1
    assert context[0].content == "Thread one"


def test_isolates_owners(store):
    store.append_message("owner-1", "thread-1", "user", "Private context")
    store.append_message("owner-2", "thread-1", "user", "Other context")

    context = store.get_context("owner-1", "thread-1")

    assert len(context) == 1
    assert context[0].content == "Private context"


def test_returns_messages_in_chronological_order(store):
    for content in ("first", "second", "third"):
        store.append_message("owner-1", "thread-1", "user", content)

    context = store.get_context("owner-1", "thread-1")

    assert [message.content for message in context] == [
        "first",
        "second",
        "third",
    ]


def test_enforces_max_message_window(tmp_path):
    store = WorkingMemoryStore(
        WorkingMemoryConfig(
            database_path=tmp_path / "memory.sqlite3",
            max_messages=2,
            max_tokens=4000,
        )
    )

    for content in ("first", "second", "third"):
        store.append_message("owner-1", "thread-1", "user", content)

    context = store.get_context("owner-1", "thread-1")

    assert [message.content for message in context] == [
        "second",
        "third",
    ]


def test_token_budget_discards_oldest_messages(tmp_path):
    store = WorkingMemoryStore(
        WorkingMemoryConfig(
            database_path=tmp_path / "memory.sqlite3",
            max_messages=20,
            max_tokens=40,
        )
    )

    store.append_message("owner-1", "thread-1", "user", "A" * 80)
    store.append_message("owner-1", "thread-1", "assistant", "B" * 80)

    context = store.get_context("owner-1", "thread-1")

    assert len(context) == 1
    assert context[0].content == "B" * 80


def test_rejects_message_larger_than_budget(tmp_path):
    store = WorkingMemoryStore(
        WorkingMemoryConfig(
            database_path=tmp_path / "memory.sqlite3",
            max_tokens=20,
        )
    )

    with pytest.raises(ValueError, match="exceeds"):
        store.append_message(
            "owner-1",
            "thread-1",
            "user",
            "A" * 100,
        )


@pytest.mark.parametrize(
    ("owner_id", "thread_id"),
    [
        ("", "thread-1"),
        ("owner-1", ""),
        (" ", "thread-1"),
        ("owner-1", " "),
    ],
)
def test_rejects_empty_scope(store, owner_id, thread_id):
    with pytest.raises(ValueError):
        store.get_context(owner_id, thread_id)


def test_rejects_unsupported_role(store):
    with pytest.raises(ValueError, match="role"):
        store.append_message(
            "owner-1",
            "thread-1",
            "system",
            "Do not store system prompts.",
        )


def test_rejects_empty_content(store):
    with pytest.raises(ValueError, match="content"):
        store.append_message(
            "owner-1",
            "thread-1",
            "user",
            "   ",
        )


@pytest.mark.parametrize(
    ("max_messages", "max_tokens"),
    [
        (0, 100),
        (10, 0),
        (-1, 100),
        (10, -1),
    ],
)
def test_rejects_invalid_budgets(tmp_path, max_messages, max_tokens):
    with pytest.raises(ValueError):
        WorkingMemoryConfig(
            database_path=tmp_path / "memory.sqlite3",
            max_messages=max_messages,
            max_tokens=max_tokens,
        )
