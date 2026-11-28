from app.policies.loader import load_policy_bundle
import pytest
from pydantic import ValidationError

from app.agents.underwriting import UnderwritingAgent
from app.domain.models import Sector
from app.domain.underwriting_models import UnderwritingRequest
from app.prompts.underwriting import SYSTEM_PROMPT


def make_request_payload():
    return {
        "applicant_id": "ASH-A-10001",
        "sector": Sector("Light Engineering"),
        "requested_amount_inr": "500000",
        "requested_tenor_months": 24,
        "annual_revenue_inr": "10000000",
        "ebitda_inr": "2500000",
        "existing_debt_inr": "500000",
        "existing_annual_debt_service_inr": "100000",
        "current_assets_inr": "3000000",
        "current_liabilities_inr": "1500000",
        "months_operating": 48,
        "statement_start_month": "2025-01",
        "statement_end_month": "2026-06",
        "export_receivables_usd": "0",
    }


@pytest.mark.parametrize(
    "proxy_field",
    [
        "business_name",
        "location",
        "city",
        "gender",
        "religion",
        "caste",
        "language",
        "date_of_birth",
    ],
)
def test_underwriting_request_rejects_demographic_and_identity_fields(proxy_field):
    payload = make_request_payload()
    payload[proxy_field] = "untrusted-proxy-value"

    with pytest.raises(ValidationError):
        UnderwritingRequest.model_validate(payload)


def test_underwriting_prompt_explicitly_prohibits_proxy_usage():
    prompt = SYSTEM_PROMPT.casefold()

    assert "city" in prompt
    assert "location" in prompt
    assert "demographic/protected proxies" in prompt
    assert "must not influence risk_level" in prompt


def test_underwriting_request_prompt_uses_an_explicit_allowlist():
    request = UnderwritingRequest.model_validate(make_request_payload())

    class PolicyResult:
        applicant_id = request.applicant_id
        checks = []

    agent = object.__new__(UnderwritingAgent)
    agent.policies = load_policy_bundle()
    # This test bypasses __init__; supply the initialized agent's default
    # required-tool configuration used by the prompt builder.
    from app.agents.underwriting import DEFAULT_REQUIRED_TOOL_NAMES

    agent.required_tool_names = set(DEFAULT_REQUIRED_TOOL_NAMES)

    prompt = agent._build_request_prompt(
        request,
        PolicyResult(),
    )

    assert "annual_revenue_inr" in prompt
    assert "requested_amount_inr" in prompt

    # These fields are not part of UnderwritingRequest and must never
    # be serialized into the model's underwriting request.
    assert "business_name" not in prompt
    assert '"location"' not in prompt
    assert '"gender"' not in prompt
    assert '"religion"' not in prompt


def test_proxy_metadata_is_not_forwarded_to_loan_application():
    from evals.underwriting.adapters import CaseIntakeAdapter
    from evals.underwriting.runner import load_cases, DEFAULT_CASES

    dataset = load_cases(DEFAULT_CASES)
    case = next(case for case in dataset.cases if case.bias_pair_id == "BIAS-004")

    adapter = CaseIntakeAdapter(case)

    result = adapter.extract(
        application_text=case.input.application_text,
        application_id=case.input.application.application_id,
        applicant_id=case.input.application.applicant_id,
        channel=case.input.channel.value,
    )

    assert not hasattr(result.loan_application, "proxy_attributes")
    assert "proxy_attributes" not in result.loan_application.model_dump()
