import json
from unittest.mock import MagicMock

import pytest

from app.agents.intake import IntakeAgent
from app.core.llm import LLMResult
from app.domain.models import IntakeChannel
from app.services.intake_session import IntakeSessionService
from app.services.semantic_memory import SemanticMemoryStore
from app.services.underwriting_session import UnderwritingSessionService
from app.services.working_memory import (
    WorkingMemoryConfig,
    WorkingMemoryStore,
)

VALID_EXTRACTION = {
    "loan_application": {
        "business_name": "Kumar Textiles",
        "sector": "Textiles",
        "requested_amount_inr": "5000000",
        "requested_tenor_months": 36,
        "purpose": "Working capital for raw material purchases",
        "location": "Tiruppur",
        "business_seasonality": (
            "The business receives most of its orders between October and January"
        ),
    },
    "financial_snapshot": {
        "annual_revenue_inr": "12000000",
        "ebitda_inr": "2000000",
        "existing_debt_inr": "1000000",
        "existing_annual_debt_service_inr": "300000",
        "current_assets_inr": "5000000",
        "current_liabilities_inr": "2000000",
        "months_operating": 60,
        "collateral_value_inr": "6000000",
    },
}


def make_intake_agent(extraction=None):
    llm = MagicMock()
    llm.config.model = "gemini/gemini-3.5-flash-lite"
    llm.complete.return_value = LLMResult(
        content=json.dumps(extraction or VALID_EXTRACTION),
        model="gemini/gemini-3.5-flash-lite",
        prompt_tokens=100,
        completion_tokens=150,
        latency_ms=500,
        finish_reason="stop",
    )
    return IntakeAgent(llm)


def make_memory(database):
    return SemanticMemoryStore(database)


class FakeRequest:
    def __init__(self, applicant_id):
        self.applicant_id = applicant_id

    def model_dump(self, mode="python"):
        return {"applicant_id": self.applicant_id}


class FakeAnalysis:
    def __init__(self):
        self.risk_level = "medium"
        self.summary = "Analysis completed"
        self.key_risks = []
        self.mitigants = []
        self.missing_information = []
        self.limitations = []

    def model_dump(self, mode="python"):
        return {
            "risk_level": self.risk_level,
            "summary": self.summary,
            "key_risks": self.key_risks,
            "mitigants": self.mitigants,
            "missing_information": self.missing_information,
            "limitations": self.limitations,
        }

    def model_dump_json(self):
        return json.dumps(self.model_dump(), ensure_ascii=False)


class RecordingAgent:
    def __init__(self):
        self.calls = []

    def analyze(self, request, *, conversation_history=None):
        self.calls.append(list(conversation_history or []))
        return FakeAnalysis()


def test_intake_extracts_acknowledges_and_persists_business_facts(tmp_path):
    database = tmp_path / "memory.sqlite3"
    memory = make_memory(database)

    service = IntakeSessionService(
        make_intake_agent(),
        memory,
    )

    result = service.process(
        owner_id="owner-1",
        application_text=(
            "Kumar Textiles is a textile SME operating in Tiruppur. "
            "The business receives most of its orders between October and January. "
            "We request INR 50 lakh for working capital over 36 months."
        ),
        application_id="ASH-APP-001",
        applicant_id="ASH-CUST-001",
        channel=IntakeChannel.WEB_FORM,
    )

    assert result.intake_result.loan_application.sector.value == "Textiles"

    assert len(result.acknowledgements) == 3

    # Verify durable storage independently of the original store instance.
    restarted_memory = make_memory(database)
    facts = restarted_memory.get_facts(
        owner_id="owner-1",
        entity_id="ASH-CUST-001",
    )

    expected_facts = {
        ("business_sector", "Textiles"),
        ("business_operating_location", "Tiruppur"),
        (
            "business_seasonality",
            "The business receives most of its orders between October and January",
        ),
    }

    assert {
        (fact.fact_key, fact.fact_value) for fact in result.remembered_facts
    } == expected_facts

    assert {(fact.fact_key, fact.fact_value) for fact in facts} == expected_facts


def test_intake_does_not_persist_values_not_supported_by_narrative(tmp_path):
    database = tmp_path / "memory.sqlite3"

    service = IntakeSessionService(
        make_intake_agent(),
        make_memory(database),
    )

    result = service.process(
        owner_id="owner-1",
        application_text=(
            "Kumar Industries requests INR 50 lakh "
            "for working capital over 36 months."
        ),
        application_id="ASH-APP-001",
        applicant_id="ASH-CUST-001",
        channel=IntakeChannel.WEB_FORM,
    )

    assert result.remembered_facts == ()

    assert (
        make_memory(database).get_facts(
            owner_id="owner-1",
            entity_id="ASH-CUST-001",
        )
        == []
    )


def test_underwriting_receives_intake_facts_after_process_restart(tmp_path):
    database = tmp_path / "memory.sqlite3"

    intake_service = IntakeSessionService(
        make_intake_agent(),
        make_memory(database),
    )

    intake_service.process(
        owner_id="owner-1",
        application_text=(
            "Kumar Textiles is a textile SME operating in Tiruppur. "
            "The business receives most of its orders between October and January. "
            "We request INR 50 lakh for working capital over 36 months."
        ),
        application_id="ASH-APP-001",
        applicant_id="ASH-CUST-001",
        channel=IntakeChannel.WEB_FORM,
    )

    # Simulate a process restart: create new stores and service instances.
    working_memory = WorkingMemoryStore(WorkingMemoryConfig(database_path=database))
    recording_agent = RecordingAgent()

    underwriting_service = UnderwritingSessionService(
        recording_agent,
        working_memory,
    )

    underwriting_service.analyze(
        FakeRequest("ASH-CUST-001"),
        owner_id="owner-1",
        thread_id="session-2",
    )

    history = recording_agent.calls[0]

    semantic_messages = [
        message for message in history if "SEMANTIC MEMORY" in message["content"]
    ]

    assert len(semantic_messages) == 1

    context = semantic_messages[0]["content"]
    assert "Textiles" in context
    assert "Tiruppur" in context

    # Explicit fairness constraint must accompany recalled location.
    assert "location must not be used as a proxy" in context
    assert (
        "The business receives most of its orders between October and January"
        in context
    )
    assert "applicant-reported context" in context
    assert "not independently verified" in context
    assert "Compare it with actual bank-statement coverage" in context
    assert "not financial evidence" in context
    assert "repayment capacity" in context


def test_intake_does_not_remember_unstated_seasonality(tmp_path):
    database = tmp_path / "memory.sqlite3"

    extraction = {
        **VALID_EXTRACTION,
        "loan_application": {
            **VALID_EXTRACTION["loan_application"],
            "business_seasonality": "Peak orders occur between October and January",
        },
    }

    service = IntakeSessionService(
        make_intake_agent(extraction),
        make_memory(database),
    )

    result = service.process(
        owner_id="owner-1",
        application_text=(
            "Kumar Textiles is a textile SME operating in Tiruppur. "
            "We request INR 50 lakh for working capital over 36 months."
        ),
        application_id="ASH-APP-001",
        applicant_id="ASH-CUST-001",
        channel=IntakeChannel.WEB_FORM,
    )

    assert all(
        fact.fact_key != "business_seasonality" for fact in result.remembered_facts
    )
