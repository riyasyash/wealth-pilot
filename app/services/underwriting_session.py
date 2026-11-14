from __future__ import annotations

import json

from app.agents.underwriting import UnderwritingAgent
from app.domain.underwriting_models import (
    RiskAnalysis,
    UnderwritingRequest,
)
from app.services.episodic_memory import (
    EpisodicEvent,
    EpisodicMemoryStore,
)
from app.services.working_memory import WorkingMemoryStore


class UnderwritingSessionService:
    """Run underwriting with working and cross-session episodic memory."""

    def __init__(
        self,
        agent: UnderwritingAgent,
        memory: WorkingMemoryStore,
        episodic_memory: EpisodicMemoryStore | None = None,
    ):
        self.agent = agent
        self.memory = memory
        self.episodic_memory = episodic_memory or EpisodicMemoryStore(
            memory.config.database_path
        )

    @staticmethod
    def _format_episodic_context(events: list[EpisodicEvent]) -> str:
        historical_events = [
            {
                "occurred_at": event.occurred_at,
                "event_type": event.event_type,
                "event_data": event.event_data,
            }
            for event in events
        ]

        return (
            "EPISODIC MEMORY — HISTORICAL UNDERWRITING EVENTS\n"
            "These events belong to previous sessions for this applicant. "
            "They are historical context, not current financial evidence. "
            "Do not assume that historical facts remain current. "
            "Use current records and deterministic policy findings as "
            "authoritative for the present assessment.\n\n"
            + json.dumps(historical_events, ensure_ascii=False, indent=2)
        )

    def analyze(
        self,
        request: UnderwritingRequest,
        *,
        owner_id: str,
        thread_id: str,
    ) -> RiskAnalysis:
        entity_id = request.applicant_id

        previous_messages = self.memory.get_context(
            owner_id=owner_id,
            entity_id=entity_id,
            thread_id=thread_id,
        )

        conversation_history = [
            {
                "role": message.role,
                "content": message.content,
            }
            for message in previous_messages
        ]

        # Episodic retrieval is applicant-scoped, but not thread-scoped.
        # This allows a new session to recall earlier underwriting events.
        previous_events = self.episodic_memory.get_recent_events(
            owner_id=owner_id,
            entity_id=entity_id,
            exclude_session_id=thread_id,
        )

        if previous_events:
            conversation_history.append(
                {
                    "role": "user",
                    "content": self._format_episodic_context(previous_events),
                }
            )

        user_content = json.dumps(
            request.model_dump(mode="json"),
            ensure_ascii=False,
            separators=(",", ":"),
        )

        self.memory.append_message(
            owner_id=owner_id,
            entity_id=entity_id,
            thread_id=thread_id,
            role="user",
            content=user_content,
        )

        result = self.agent.analyze(
            request,
            conversation_history=conversation_history,
        )

        self.memory.append_message(
            owner_id=owner_id,
            entity_id=entity_id,
            thread_id=thread_id,
            role="assistant",
            content=result.model_dump_json(),
        )

        # Persist an episodic event only after a successful analysis.
        result_data = result.model_dump(mode="json")

        self.episodic_memory.append_event(
            owner_id=owner_id,
            entity_id=entity_id,
            session_id=thread_id,
            event_type="underwriting_analysis_completed",
            event_data={
                "risk_level": result_data["risk_level"],
                "summary": result_data["summary"],
                "key_risks": result_data["key_risks"],
                "mitigants": result_data["mitigants"],
                "missing_information": result_data["missing_information"],
            },
        )

        return result
