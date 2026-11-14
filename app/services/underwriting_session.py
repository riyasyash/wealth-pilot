from __future__ import annotations

import json

from app.agents.underwriting import UnderwritingAgent
from app.domain.underwriting_models import (
    RiskAnalysis,
    UnderwritingRequest,
)
from app.services.working_memory import WorkingMemoryStore


class UnderwritingSessionService:
    """Run underwriting analysis with owner/applicant/thread-scoped history."""

    def __init__(
        self,
        agent: UnderwritingAgent,
        memory: WorkingMemoryStore,
    ):
        self.agent = agent
        self.memory = memory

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

        return result
