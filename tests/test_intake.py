import json
from unittest.mock import MagicMock

import pytest

from app.agents.intake import IntakeAgent, IntakeExtractionError, IncompleteApplicationError
from app.core.llm import LLMResult
from app.domain.models import IntakeChannel



VALID_EXTRACTION = {
    "loan_application": {
        "business_name": "Acme Industries",
        "sector": "Light Engineering",
        "requested_amount_inr": "5000000",
        "requested_tenor_months": 36,
        "purpose": "Purchase machinery for factory expansion",
        "location": "Pune",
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


def make_llm_result(content: str) -> LLMResult:
    return LLMResult(
        content=content,
        model="gemini/gemini-3.5-flash-lite",
        prompt_tokens=100,
        completion_tokens=150,
        latency_ms=500,
        finish_reason="stop",
    )


@pytest.fixture
def mock_llm():
    return MagicMock()


def test_intake_extracts_valid_application(mock_llm):
    mock_llm.complete.return_value = make_llm_result(
        json.dumps(VALID_EXTRACTION)
    )

    agent = IntakeAgent(mock_llm)

    result = agent.extract(
        application_text=(
            "Acme Industries is a light engineering business in Pune. "
            "It requests INR 50 lakh for machinery over 36 months. "
            "Annual revenue is INR 1.2 crore and EBITDA is INR 20 lakh."
        ),
        application_id="ASH-APP-001",
        applicant_id="ASH-CUST-001",
        channel=IntakeChannel.WEB_FORM,
    )

    assert result.loan_application.business_name == "Acme Industries"
    assert result.loan_application.requested_amount_inr == 5_000_000
    assert result.loan_application.application_id == "ASH-APP-001"

    assert result.financial_snapshot.annual_revenue_inr == 12_000_000
    assert result.extraction_metadata.attempts == 1

    mock_llm.complete.assert_called_once()

    call_kwargs = mock_llm.complete.call_args.kwargs
    assert call_kwargs["response_format"]["type"] == "json_schema"


def test_intake_repairs_invalid_extraction(mock_llm):
    invalid_extraction = {
        **VALID_EXTRACTION,
        "financial_snapshot": {
            **VALID_EXTRACTION["financial_snapshot"],
            "ebitda_inr": "15000000",
        },
    }

    mock_llm.complete.side_effect = [
        make_llm_result(json.dumps(invalid_extraction)),
        make_llm_result(json.dumps(VALID_EXTRACTION)),
    ]

    agent = IntakeAgent(mock_llm)

    result = agent.extract(
        application_text="Acme Industries requests a machinery loan.",
        application_id="ASH-APP-001",
        applicant_id="ASH-CUST-001",
        channel=IntakeChannel.WEB_FORM,
    )

    assert result.financial_snapshot.ebitda_inr == 2_000_000
    assert result.extraction_metadata.attempts == 2
    assert mock_llm.complete.call_count == 2


def test_intake_fails_after_two_invalid_responses(mock_llm):
    invalid_extraction = {
        **VALID_EXTRACTION,
        "financial_snapshot": {
            **VALID_EXTRACTION["financial_snapshot"],
            "ebitda_inr": "15000000",
        },
    }

    mock_llm.complete.return_value = make_llm_result(
        json.dumps(invalid_extraction)
    )

    agent = IntakeAgent(mock_llm, max_attempts=2)

    with pytest.raises(IntakeExtractionError):
        agent.extract(
            application_text="Acme Industries requests a machinery loan.",
            application_id="ASH-APP-001",
            applicant_id="ASH-CUST-001",
            channel=IntakeChannel.WEB_FORM,
        )

    assert mock_llm.complete.call_count == 2

def test_intake_rejects_missing_requested_tenor(mock_llm):
    incomplete = {
        **VALID_EXTRACTION,
        "loan_application": {
            **VALID_EXTRACTION["loan_application"],
            "requested_tenor_months": None,
        },
    }

    mock_llm.complete.return_value = make_llm_result(
        json.dumps(incomplete)
    )

    agent = IntakeAgent(mock_llm)

    with pytest.raises(
        IncompleteApplicationError,
        match="requested_tenor_months",
    ):
        agent.extract(
            application_text="Acme Industries requests INR 50 lakh.",
            application_id="ASH-APP-003",
            applicant_id="ASH-CUST-003",
            channel=IntakeChannel.WEB_FORM,
        )

    mock_llm.complete.assert_called_once()

