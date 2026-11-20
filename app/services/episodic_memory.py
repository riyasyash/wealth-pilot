from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4

EpisodicEventType = Literal[
    "underwriting_analysis_completed",
    "underwriting_analysis_revised",
]

ALLOWED_RISK_LEVELS = {
    "low",
    "medium",
    "high",
    "unable_to_assess",
}

EVENT_DATA_FIELDS = {
    "risk_level",
    "summary",
    "key_risks",
    "mitigants",
    "missing_information",
}


@dataclass(frozen=True)
class EpisodicEvent:
    event_id: str
    owner_id: str
    entity_id: str
    session_id: str
    event_type: EpisodicEventType
    event_data: dict
    occurred_at: str


class EpisodicMemoryStore:
    """Persistent, applicant-scoped history of meaningful underwriting events."""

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
                CREATE TABLE IF NOT EXISTS episodic_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL UNIQUE,
                    owner_id TEXT NOT NULL,
                    entity_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    event_data TEXT NOT NULL,
                    occurred_at TEXT NOT NULL
                )
                """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_episodic_events_scope
                    ON episodic_events(owner_id, entity_id, occurred_at DESC, id DESC)
                """)
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _validate_scope(
        owner_id: str,
        entity_id: str,
        session_id: str,
    ) -> None:
        for name, value in (
            ("owner_id", owner_id),
            ("entity_id", entity_id),
            ("session_id", session_id),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")

    @staticmethod
    def _validate_event_data(event_data: dict) -> dict:
        if not isinstance(event_data, dict):
            raise ValueError("event_data must be a dictionary")

        if set(event_data) != EVENT_DATA_FIELDS:
            raise ValueError(
                "event_data must contain exactly the approved event fields"
            )

        risk_level = event_data["risk_level"]
        if not isinstance(risk_level, str) or risk_level not in ALLOWED_RISK_LEVELS:
            raise ValueError("Unsupported risk_level")

        summary = event_data["summary"]
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("summary must be a non-empty string")
        if len(summary) > 4000:
            raise ValueError("summary exceeds the event storage limit")

        validated = {
            "risk_level": risk_level,
            "summary": summary.strip(),
        }

        for field in ("key_risks", "mitigants", "missing_information"):
            values = event_data[field]

            if (
                not isinstance(values, list)
                or len(values) > 20
                or any(
                    not isinstance(value, str) or not value.strip() or len(value) > 500
                    for value in values
                )
            ):
                raise ValueError(f"{field} must be a list of non-empty strings")

            validated[field] = [value.strip() for value in values]

        return validated

    def append_event(
        self,
        *,
        owner_id: str,
        entity_id: str,
        session_id: str,
        event_type: EpisodicEventType,
        event_data: dict,
    ) -> EpisodicEvent:
        self._validate_scope(owner_id, entity_id, session_id)

        if event_type not in (
            "underwriting_analysis_completed",
            "underwriting_analysis_revised",
        ):
            raise ValueError("Unsupported episodic event type")

        validated_data = self._validate_event_data(event_data)
        event_id = str(uuid4())
        occurred_at = datetime.now(timezone.utc).isoformat()

        connection = self._connection()

        try:
            connection.execute(
                """
                INSERT INTO episodic_events (
                    event_id,
                    owner_id,
                    entity_id,
                    session_id,
                    event_type,
                    event_data,
                    occurred_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    owner_id.strip(),
                    entity_id.strip(),
                    session_id.strip(),
                    event_type,
                    json.dumps(validated_data, ensure_ascii=False),
                    occurred_at,
                ),
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

        return EpisodicEvent(
            event_id=event_id,
            owner_id=owner_id.strip(),
            entity_id=entity_id.strip(),
            session_id=session_id.strip(),
            event_type=event_type,
            event_data=validated_data,
            occurred_at=occurred_at,
        )

    def get_recent_events(
        self,
        *,
        owner_id: str,
        entity_id: str,
        limit: int = 5,
        exclude_session_id: str | None = None,
    ) -> list[EpisodicEvent]:
        """Return recent events across sessions, in chronological order."""

        if not isinstance(owner_id, str) or not owner_id.strip():
            raise ValueError("owner_id must be a non-empty string")

        if not isinstance(entity_id, str) or not entity_id.strip():
            raise ValueError("entity_id must be a non-empty string")

        if limit < 1:
            raise ValueError("limit must be positive")

        if exclude_session_id is not None and (
            not isinstance(exclude_session_id, str) or not exclude_session_id.strip()
        ):
            raise ValueError("exclude_session_id must be non-empty when provided")

        connection = self._connection()

        try:
            rows = connection.execute(
                """
                SELECT
                    event_id,
                    owner_id,
                    entity_id,
                    session_id,
                    event_type,
                    event_data,
                    occurred_at
                FROM episodic_events
                WHERE owner_id = ?
                  AND entity_id = ?
                  AND (? IS NULL OR session_id != ?)
                ORDER BY occurred_at DESC, id DESC
                LIMIT ?
                """,
                (
                    owner_id.strip(),
                    entity_id.strip(),
                    exclude_session_id,
                    exclude_session_id,
                    limit,
                ),
            ).fetchall()
        finally:
            connection.close()

        events = [
            EpisodicEvent(
                event_id=row["event_id"],
                owner_id=row["owner_id"],
                entity_id=row["entity_id"],
                session_id=row["session_id"],
                event_type=row["event_type"],
                event_data=json.loads(row["event_data"]),
                occurred_at=row["occurred_at"],
            )
            for row in rows
        ]

        events.reverse()
        return events
