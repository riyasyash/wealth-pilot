from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4

ProcedureSource = Literal[
    "human_confirmation",
    "verified_document",
]

ProcedureTaskType = Literal["underwriting",]

ALLOWED_PROCEDURE_KEYS = {
    "bank_statement_review",
    "seasonality_validation",
    "cash_flow_reconciliation",
    "missing_document_followup",
}

ALLOWED_SOURCES = {
    "human_confirmation",
    "verified_document",
}

ALLOWED_TASK_TYPES = {
    "underwriting",
}


@dataclass(frozen=True)
class ProceduralMemory:
    procedure_id: str
    owner_id: str
    entity_id: str
    procedure_key: str
    task_type: ProcedureTaskType
    instruction: str
    source: ProcedureSource
    version: int
    created_at: str
    updated_at: str


class ProceduralMemoryStore:
    """Persistent, owner- and applicant-scoped task procedures."""

    def __init__(self, database_path: Path):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connection(self):
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 10000")
        return connection

    def _initialize(self) -> None:
        connection = self._connection()

        try:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS procedural_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    procedure_id TEXT NOT NULL UNIQUE,
                    owner_id TEXT NOT NULL,
                    entity_id TEXT NOT NULL,
                    procedure_key TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    instruction TEXT NOT NULL,
                    source TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1
                        CHECK (is_active IN (0, 1)),
                    UNIQUE(owner_id, entity_id, procedure_key)
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_procedural_memories_scope
                ON procedural_memories(
                    owner_id,
                    entity_id,
                    task_type,
                    is_active,
                    updated_at
                )
            """)

            connection.commit()

        except Exception:
            connection.rollback()
            raise

        finally:
            connection.close()

    @staticmethod
    def _validate_scope(owner_id: str, entity_id: str) -> None:
        for name, value in (
            ("owner_id", owner_id),
            ("entity_id", entity_id),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")

    @staticmethod
    def _validate_procedure(
        procedure_key: str,
        task_type: str,
        instruction: str,
        source: str,
    ) -> None:
        if procedure_key not in ALLOWED_PROCEDURE_KEYS:
            raise ValueError("Unsupported procedure key")

        if task_type not in ALLOWED_TASK_TYPES:
            raise ValueError("Unsupported procedure task type")

        if source not in ALLOWED_SOURCES:
            raise ValueError("Unsupported procedure source")

        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("instruction must be a non-empty string")

        if len(instruction) > 2000:
            raise ValueError("instruction exceeds the storage limit")

    def upsert_procedure(
        self,
        *,
        owner_id: str,
        entity_id: str,
        procedure_key: str,
        task_type: ProcedureTaskType,
        instruction: str,
        source: ProcedureSource,
    ) -> ProceduralMemory:
        """Create a procedure or update its existing version."""

        self._validate_scope(owner_id, entity_id)
        self._validate_procedure(
            procedure_key,
            task_type,
            instruction,
            source,
        )

        owner_id = owner_id.strip()
        entity_id = entity_id.strip()
        instruction = instruction.strip()

        now = datetime.now(timezone.utc).isoformat()
        procedure_id = str(uuid4())

        connection = self._connection()

        try:
            connection.execute(
                """
                INSERT INTO procedural_memories (
                    procedure_id,
                    owner_id,
                    entity_id,
                    procedure_key,
                    task_type,
                    instruction,
                    source,
                    version,
                    created_at,
                    updated_at,
                    is_active
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?, 1)
                ON CONFLICT(owner_id, entity_id, procedure_key)
                DO UPDATE SET
                    task_type = excluded.task_type,
                    instruction = excluded.instruction,
                    source = excluded.source,
                    version = procedural_memories.version + 1,
                    updated_at = excluded.updated_at,
                    is_active = 1
                """,
                (
                    procedure_id,
                    owner_id,
                    entity_id,
                    procedure_key,
                    task_type,
                    instruction,
                    source,
                    now,
                    now,
                ),
            )

            row = connection.execute(
                """
                SELECT *
                FROM procedural_memories
                WHERE owner_id = ?
                  AND entity_id = ?
                  AND procedure_key = ?
                """,
                (owner_id, entity_id, procedure_key),
            ).fetchone()

            connection.commit()

        except Exception:
            connection.rollback()
            raise

        finally:
            connection.close()

        return self._to_procedure(row)

    def get_procedures(
        self,
        *,
        owner_id: str,
        entity_id: str,
        task_type: ProcedureTaskType,
        limit: int = 10,
    ) -> list[ProceduralMemory]:
        """Retrieve active procedures for one owner, applicant and task."""

        self._validate_scope(owner_id, entity_id)

        if task_type not in ALLOWED_TASK_TYPES:
            raise ValueError("Unsupported procedure task type")

        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("limit must be a positive integer")

        connection = self._connection()

        try:
            rows = connection.execute(
                """
                SELECT *
                FROM procedural_memories
                WHERE owner_id = ?
                  AND entity_id = ?
                  AND task_type = ?
                  AND is_active = 1
                ORDER BY updated_at DESC, id DESC
                LIMIT ?
                """,
                (
                    owner_id.strip(),
                    entity_id.strip(),
                    task_type,
                    limit,
                ),
            ).fetchall()

        finally:
            connection.close()

        return [self._to_procedure(row) for row in rows]

    def deactivate_procedure(
        self,
        *,
        owner_id: str,
        entity_id: str,
        procedure_key: str,
    ) -> bool:
        """Deactivate a procedure while retaining its audit record."""

        self._validate_scope(owner_id, entity_id)

        if procedure_key not in ALLOWED_PROCEDURE_KEYS:
            raise ValueError("Unsupported procedure key")

        connection = self._connection()

        try:
            cursor = connection.execute(
                """
                UPDATE procedural_memories
                SET is_active = 0,
                    updated_at = ?
                WHERE owner_id = ?
                  AND entity_id = ?
                  AND procedure_key = ?
                  AND is_active = 1
                """,
                (
                    datetime.now(timezone.utc).isoformat(),
                    owner_id.strip(),
                    entity_id.strip(),
                    procedure_key,
                ),
            )

            connection.commit()
            return cursor.rowcount > 0

        except Exception:
            connection.rollback()
            raise

        finally:
            connection.close()

    @staticmethod
    def _to_procedure(row: sqlite3.Row) -> ProceduralMemory:
        return ProceduralMemory(
            procedure_id=row["procedure_id"],
            owner_id=row["owner_id"],
            entity_id=row["entity_id"],
            procedure_key=row["procedure_key"],
            task_type=row["task_type"],
            instruction=row["instruction"],
            source=row["source"],
            version=row["version"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
