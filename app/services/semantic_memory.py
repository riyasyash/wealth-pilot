from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4

SemanticFactType = Literal[
    "business_profile",
    "underwriting_preference",
    "operational_constraint",
]

SemanticFactSource = Literal[
    "user_statement",
    "verified_document",
    "human_confirmation",
]

ALLOWED_FACT_KEYS = {
    "business_sector",
    "business_operating_location",
    "business_model",
    "operating_history",
    "business_seasonality",
    "repayment_preference",
    "documentation_preference",
}

ALLOWED_FACT_TYPES = {
    "business_profile",
    "underwriting_preference",
    "operational_constraint",
}

ALLOWED_SOURCES = {
    "user_statement",
    "verified_document",
    "human_confirmation",
}


@dataclass(frozen=True)
class SemanticFact:
    fact_id: str
    owner_id: str
    entity_id: str
    fact_key: str
    fact_value: str
    fact_type: SemanticFactType
    source: SemanticFactSource
    created_at: str
    updated_at: str


class SemanticMemoryStore:
    """Persistent, owner- and applicant-scoped stable facts."""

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
                CREATE TABLE IF NOT EXISTS semantic_facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    fact_id TEXT NOT NULL UNIQUE,
                    owner_id TEXT NOT NULL,
                    entity_id TEXT NOT NULL,
                    fact_key TEXT NOT NULL,
                    fact_value TEXT NOT NULL,
                    fact_type TEXT NOT NULL,
                    source TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1
                        CHECK (is_active IN (0, 1)),
                    UNIQUE(owner_id, entity_id, fact_key)
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_semantic_facts_scope
                ON semantic_facts(owner_id, entity_id, is_active, updated_at)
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
    def _validate_fact(
        fact_key: str,
        fact_value: str,
        fact_type: str,
        source: str,
    ) -> None:
        if fact_key not in ALLOWED_FACT_KEYS:
            raise ValueError("Unsupported semantic fact key")

        if fact_type not in ALLOWED_FACT_TYPES:
            raise ValueError("Unsupported semantic fact type")

        if source not in ALLOWED_SOURCES:
            raise ValueError("Unsupported semantic fact source")

        if not isinstance(fact_value, str) or not fact_value.strip():
            raise ValueError("fact_value must be a non-empty string")

        if len(fact_value) > 1000:
            raise ValueError("fact_value exceeds the storage limit")

        if re.search(r"[\r\n]", fact_value):
            raise ValueError("fact_value must be a single-line value")

    def upsert_fact(
        self,
        *,
        owner_id: str,
        entity_id: str,
        fact_key: str,
        fact_value: str,
        fact_type: SemanticFactType,
        source: SemanticFactSource,
    ) -> SemanticFact:
        """Create a fact or replace its existing value within the same scope."""

        self._validate_scope(owner_id, entity_id)
        self._validate_fact(fact_key, fact_value, fact_type, source)

        owner_id = owner_id.strip()
        entity_id = entity_id.strip()
        fact_value = fact_value.strip()

        now = datetime.now(timezone.utc).isoformat()
        fact_id = str(uuid4())

        connection = self._connection()

        try:
            connection.execute(
                """
                INSERT INTO semantic_facts (
                    fact_id,
                    owner_id,
                    entity_id,
                    fact_key,
                    fact_value,
                    fact_type,
                    source,
                    created_at,
                    updated_at,
                    is_active
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                ON CONFLICT(owner_id, entity_id, fact_key)
                DO UPDATE SET
                    fact_value = excluded.fact_value,
                    fact_type = excluded.fact_type,
                    source = excluded.source,
                    updated_at = excluded.updated_at,
                    is_active = 1
                """,
                (
                    fact_id,
                    owner_id,
                    entity_id,
                    fact_key,
                    fact_value,
                    fact_type,
                    source,
                    now,
                    now,
                ),
            )

            row = connection.execute(
                """
                SELECT *
                FROM semantic_facts
                WHERE owner_id = ?
                  AND entity_id = ?
                  AND fact_key = ?
                """,
                (owner_id, entity_id, fact_key),
            ).fetchone()

            connection.commit()

        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

        return self._to_fact(row)

    def get_facts(
        self,
        *,
        owner_id: str,
        entity_id: str,
        limit: int = 20,
    ) -> list[SemanticFact]:
        """Retrieve active stable facts for one owner and applicant."""

        self._validate_scope(owner_id, entity_id)

        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("limit must be a positive integer")

        connection = self._connection()

        try:
            rows = connection.execute(
                """
                SELECT *
                FROM semantic_facts
                WHERE owner_id = ?
                  AND entity_id = ?
                  AND is_active = 1
                ORDER BY updated_at DESC, id DESC
                LIMIT ?
                """,
                (owner_id.strip(), entity_id.strip(), limit),
            ).fetchall()
        finally:
            connection.close()

        return [self._to_fact(row) for row in rows]

    def deactivate_fact(
        self,
        *,
        owner_id: str,
        entity_id: str,
        fact_key: str,
    ) -> bool:
        """Deactivate a fact without deleting its audit history."""

        self._validate_scope(owner_id, entity_id)

        if fact_key not in ALLOWED_FACT_KEYS:
            raise ValueError("Unsupported semantic fact key")

        connection = self._connection()

        try:
            cursor = connection.execute(
                """
                UPDATE semantic_facts
                SET is_active = 0,
                    updated_at = ?
                WHERE owner_id = ?
                  AND entity_id = ?
                  AND fact_key = ?
                  AND is_active = 1
                """,
                (
                    datetime.now(timezone.utc).isoformat(),
                    owner_id.strip(),
                    entity_id.strip(),
                    fact_key,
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
    def _to_fact(row: sqlite3.Row) -> SemanticFact:
        return SemanticFact(
            fact_id=row["fact_id"],
            owner_id=row["owner_id"],
            entity_id=row["entity_id"],
            fact_key=row["fact_key"],
            fact_value=row["fact_value"],
            fact_type=row["fact_type"],
            source=row["source"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
