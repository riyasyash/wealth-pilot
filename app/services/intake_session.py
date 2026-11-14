from __future__ import annotations

import re
from dataclasses import dataclass

from app.agents.intake import IntakeAgent
from app.domain.models import IntakeChannel, IntakeResult
from app.services.semantic_memory import (
    SemanticFact,
    SemanticMemoryStore,
)


@dataclass(frozen=True)
class IntakeSessionResult:
    intake_result: IntakeResult
    remembered_facts: tuple[SemanticFact, ...]

    @property
    def acknowledgements(self) -> list[str]:
        return [
            f"Remembered {fact.fact_key}: {fact.fact_value}"
            for fact in self.remembered_facts
        ]


class IntakeSessionService:
    """Extract an application and persist explicitly supported business facts."""

    def __init__(
        self,
        agent: IntakeAgent,
        semantic_memory: SemanticMemoryStore,
    ):
        self.agent = agent
        self.semantic_memory = semantic_memory

    @staticmethod
    def _normalize(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()

    @classmethod
    def _contains_phrase(cls, narrative: str, phrase: str) -> bool:
        normalized_narrative = f" {cls._normalize(narrative)} "
        normalized_phrase = f" {cls._normalize(phrase)} "

        return bool(normalized_phrase.strip()) and (
            normalized_phrase in normalized_narrative
        )

    @staticmethod
    def _sector_evidence_terms(sector: str) -> tuple[str, ...]:
        """Allow the enum label and its simple singular form as evidence."""

        terms = [sector]
        words = sector.split()

        if words and words[-1].endswith("s") and len(words[-1]) > 1:
            singular = " ".join(words[:-1] + [words[-1][:-1]])
            terms.append(singular)

        return tuple(terms)

    def process(
        self,
        *,
        owner_id: str,
        application_text: str,
        application_id: str,
        applicant_id: str,
        channel: IntakeChannel,
    ) -> IntakeSessionResult:
        if not isinstance(owner_id, str) or not owner_id.strip():
            raise ValueError("owner_id must be a non-empty string")

        # The existing structured intake and validation remain authoritative.
        result = self.agent.extract(
            application_text=application_text,
            application_id=application_id,
            applicant_id=applicant_id,
            channel=channel,
        )

        application = result.loan_application
        narrative = result.raw_narrative
        remembered: list[SemanticFact] = []

        # Write sector only if the extracted enum value is supported
        # by the original applicant narrative.
        sector = application.sector.value
        if any(
            self._contains_phrase(narrative, term)
            for term in self._sector_evidence_terms(sector)
        ):
            remembered.append(
                self.semantic_memory.upsert_fact(
                    owner_id=owner_id,
                    entity_id=application.applicant_id,
                    fact_key="business_sector",
                    fact_value=sector,
                    fact_type="business_profile",
                    source="user_statement",
                )
            )
        # Store applicant-reported seasonality only when the extracted
        # description is directly supported by the original narrative.
        seasonality = application.business_seasonality
        if (
            isinstance(seasonality, str)
            and seasonality.strip()
            and self._contains_phrase(narrative, seasonality)
        ):
            remembered.append(
                self.semantic_memory.upsert_fact(
                    owner_id=owner_id,
                    entity_id=application.applicant_id,
                    fact_key="business_seasonality",
                    fact_value=seasonality.strip(),
                    fact_type="business_profile",
                    source="user_statement",
                )
            )

        # Location is retained as contextual information only.
        # It is never a creditworthiness or risk feature.
        location = application.location
        if (
            isinstance(location, str)
            and location.strip()
            and self._contains_phrase(narrative, location)
        ):
            remembered.append(
                self.semantic_memory.upsert_fact(
                    owner_id=owner_id,
                    entity_id=application.applicant_id,
                    fact_key="business_operating_location",
                    fact_value=location.strip(),
                    fact_type="business_profile",
                    source="user_statement",
                )
            )

        return IntakeSessionResult(
            intake_result=result,
            remembered_facts=tuple(remembered),
        )
