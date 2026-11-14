import sqlite3

import pytest

from app.services.working_memory import (
    LEGACY_ENTITY_ID,
    WorkingMemoryConfig,
    WorkingMemoryStore,
)

OWNER = "owner-1"
ENTITY = "applicant-1"
THREAD = "thread-1"


@pytest.fixture
def store(tmp_path):
    return WorkingMemoryStore(
        WorkingMemoryConfig(
            database_path=tmp_path / "memory.sqlite3",
            max_messages=20,
            max_tokens=4000,
        )
    )


def append(store, content, role="user", **scope):
    return store.append_message(
        owner_id=scope.get("owner_id", OWNER),
        entity_id=scope.get("entity_id", ENTITY),
        thread_id=scope.get("thread_id", THREAD),
        role=role,
        content=content,
    )


def context(store, **scope):
    return store.get_context(
        owner_id=scope.get("owner_id", OWNER),
        entity_id=scope.get("entity_id", ENTITY),
        thread_id=scope.get("thread_id", THREAD),
    )


def test_persists_messages_after_store_recreation(tmp_path):
    database = tmp_path / "memory.sqlite3"

    first_store = WorkingMemoryStore(WorkingMemoryConfig(database_path=database))
    append(first_store, "Assess this application.")
    append(first_store, "I will assess the evidence.", role="assistant")

    restarted_store = WorkingMemoryStore(WorkingMemoryConfig(database_path=database))

    messages = context(restarted_store)

    assert [message.role for message in messages] == ["user", "assistant"]
    assert messages[0].content == "Assess this application."


def test_isolates_threads(store):
    append(store, "Thread one")
    append(store, "Thread two", thread_id="thread-2")

    messages = context(store)

    assert [message.content for message in messages] == ["Thread one"]


def test_isolates_owners(store):
    append(store, "Private context")
    append(store, "Other context", owner_id="owner-2")

    messages = context(store)

    assert [message.content for message in messages] == ["Private context"]


def test_isolates_applicants(store):
    append(store, "Applicant one context")
    append(store, "Applicant two context", entity_id="applicant-2")

    messages = context(store)

    assert [message.content for message in messages] == ["Applicant one context"]


def test_returns_messages_in_chronological_order(store):
    for content in ("first", "second", "third"):
        append(store, content)

    messages = context(store)

    assert [message.content for message in messages] == [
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
        append(store, content)

    messages = context(store)

    assert [message.content for message in messages] == ["second", "third"]


def test_token_budget_discards_oldest_messages(tmp_path):
    store = WorkingMemoryStore(
        WorkingMemoryConfig(
            database_path=tmp_path / "memory.sqlite3",
            max_messages=20,
            max_tokens=40,
        )
    )

    append(store, "A" * 80)
    append(store, "B" * 80, role="assistant")

    messages = context(store)

    assert len(messages) == 1
    assert messages[0].content == "B" * 80


def test_rejects_message_larger_than_budget(tmp_path):
    store = WorkingMemoryStore(
        WorkingMemoryConfig(
            database_path=tmp_path / "memory.sqlite3",
            max_tokens=20,
        )
    )

    with pytest.raises(ValueError, match="exceeds"):
        append(store, "A" * 100)


@pytest.mark.parametrize(
    ("owner_id", "entity_id", "thread_id"),
    [
        ("", ENTITY, THREAD),
        (OWNER, "", THREAD),
        (OWNER, ENTITY, ""),
        (" ", ENTITY, THREAD),
        (OWNER, " ", THREAD),
        (OWNER, ENTITY, " "),
    ],
)
def test_rejects_empty_scope(store, owner_id, entity_id, thread_id):
    with pytest.raises(ValueError):
        store.get_context(owner_id, entity_id, thread_id)


def test_rejects_unsupported_role(store):
    with pytest.raises(ValueError, match="role"):
        append(store, "Invalid role", role="system")


def test_rejects_empty_content(store):
    with pytest.raises(ValueError, match="content"):
        append(store, "   ")


@pytest.mark.parametrize(
    ("max_messages", "max_tokens"),
    [(0, 100), (10, 0), (-1, 100), (10, -1)],
)
def test_rejects_invalid_budgets(tmp_path, max_messages, max_tokens):
    with pytest.raises(ValueError):
        WorkingMemoryConfig(
            database_path=tmp_path / "memory.sqlite3",
            max_messages=max_messages,
            max_tokens=max_tokens,
        )


def test_migrates_legacy_database_without_exposing_unscoped_history(tmp_path):
    database = tmp_path / "legacy.sqlite3"

    connection = sqlite3.connect(database)
    connection.execute("""
        CREATE TABLE working_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            owner_id TEXT NOT NULL,
            thread_id TEXT NOT NULL,
            role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
            content TEXT NOT NULL,
            created_at TEXT NOT NULL,
            estimated_tokens INTEGER NOT NULL CHECK (estimated_tokens > 0)
        )
        """)
    connection.execute(
        """
        INSERT INTO working_messages (
            owner_id, thread_id, role, content, created_at, estimated_tokens
        )
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            OWNER,
            THREAD,
            "user",
            "Legacy applicant context",
            "2026-11-01T00:00:00+00:00",
            10,
        ),
    )
    connection.commit()
    connection.close()

    migrated_store = WorkingMemoryStore(WorkingMemoryConfig(database_path=database))

    assert context(migrated_store) == []

    # The legacy record remains present, but is explicitly unscoped.
    with sqlite3.connect(database) as connection:
        row = connection.execute("SELECT entity_id FROM working_messages").fetchone()

    assert row[0] == LEGACY_ENTITY_ID


def test_rejects_reserved_legacy_entity_id(store):
    with pytest.raises(ValueError, match="reserved"):
        store.get_context(
            OWNER,
            LEGACY_ENTITY_ID,
            THREAD,
        )

    with pytest.raises(ValueError, match="reserved"):
        store.append_message(
            OWNER,
            LEGACY_ENTITY_ID,
            THREAD,
            "user",
            "Attempt to access legacy records",
        )
