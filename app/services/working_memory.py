from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from math import ceil
from pathlib import Path
from typing import Generator, Literal

MessageRole = Literal["user", "assistant"]
LEGACY_ENTITY_ID = "__legacy_unscoped__"


@dataclass
class WorkingMemoryConfig:
    database_path: Path = Path("data/wealthpilot/runtime/memory.sqlite3")
    max_messages: int = 20
    max_tokens: int = 4000

    def __post_init__(self) -> None:
        self.database_path = Path(self.database_path)

        if self.max_messages < 1:
            raise ValueError("max_messages must be positive")

        if self.max_tokens < 1:
            raise ValueError("max_tokens must be positive")


@dataclass(frozen=True)
class WorkingMessage:
    id: int
    role: MessageRole
    content: str
    created_at: str
    estimated_tokens: int


class WorkingMemoryStore:
    """Persistent conversation history scoped by owner, entity and thread."""

    def __init__(self, config: WorkingMemoryConfig | None = None):
        self.config = config or WorkingMemoryConfig()
        self.config.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        connection = sqlite3.connect(self.config.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 10000")

        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connection() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS working_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    owner_id TEXT NOT NULL,
                    entity_id TEXT NOT NULL,
                    thread_id TEXT NOT NULL,
                    role TEXT NOT NULL
                        CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    estimated_tokens INTEGER NOT NULL
                        CHECK (estimated_tokens > 0)
                )
                """)

            columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(working_messages)"
                ).fetchall()
            }

            # Existing databases used owner_id + thread_id only.
            # Do not guess the applicant for those historical records.
            if "entity_id" not in columns:
                connection.execute("""
                    ALTER TABLE working_messages
                    ADD COLUMN entity_id TEXT NOT NULL
                    DEFAULT '__legacy_unscoped__'
                    """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_working_messages_scope_v2
                ON working_messages(owner_id, entity_id, thread_id, id)
                """)

    @staticmethod
    def estimate_tokens(content: str) -> int:
        """Deterministic estimate, not a model-specific tokenizer."""
        return ceil(len(content) / 4) + 4

    @staticmethod
    def _validate_scope(
        owner_id: str,
        entity_id: str,
        thread_id: str,
    ) -> None:
        for name, value in (
            ("owner_id", owner_id),
            ("entity_id", entity_id),
            ("thread_id", thread_id),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
            if entity_id.strip() == LEGACY_ENTITY_ID:
                raise ValueError("entity_id is reserved for legacy records")

    def append_message(
        self,
        owner_id: str,
        entity_id: str,
        thread_id: str,
        role: MessageRole,
        content: str,
    ) -> WorkingMessage:
        """Persist a message within an owner/entity/thread scope."""

        self._validate_scope(owner_id, entity_id, thread_id)

        if role not in ("user", "assistant"):
            raise ValueError("role must be 'user' or 'assistant'")

        if not isinstance(content, str) or not content.strip():
            raise ValueError("content must be a non-empty string")

        owner_id = owner_id.strip()
        entity_id = entity_id.strip()
        thread_id = thread_id.strip()
        estimated_tokens = self.estimate_tokens(content)

        if estimated_tokens > self.config.max_tokens:
            raise ValueError(
                "Message exceeds the configured working-memory token budget"
            )

        created_at = datetime.now(timezone.utc).isoformat()

        with self._connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO working_messages (
                    owner_id,
                    entity_id,
                    thread_id,
                    role,
                    content,
                    created_at,
                    estimated_tokens
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    owner_id,
                    entity_id,
                    thread_id,
                    role,
                    content,
                    created_at,
                    estimated_tokens,
                ),
            )
            message_id = cursor.lastrowid

        return WorkingMessage(
            id=message_id,
            role=role,
            content=content,
            created_at=created_at,
            estimated_tokens=estimated_tokens,
        )

    def get_context(
        self,
        owner_id: str,
        entity_id: str,
        thread_id: str,
    ) -> list[WorkingMessage]:
        """Return the newest contiguous message window within both budgets."""

        self._validate_scope(owner_id, entity_id, thread_id)

        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT id, role, content, created_at, estimated_tokens
                FROM working_messages
                WHERE owner_id = ? AND entity_id = ? AND thread_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (
                    owner_id.strip(),
                    entity_id.strip(),
                    thread_id.strip(),
                    self.config.max_messages,
                ),
            ).fetchall()

        selected: list[WorkingMessage] = []
        tokens_used = 0

        for row in rows:
            message_tokens = row["estimated_tokens"]

            if tokens_used + message_tokens > self.config.max_tokens:
                break

            selected.append(
                WorkingMessage(
                    id=row["id"],
                    role=row["role"],
                    content=row["content"],
                    created_at=row["created_at"],
                    estimated_tokens=message_tokens,
                )
            )
            tokens_used += message_tokens

        selected.reverse()
        return selected
