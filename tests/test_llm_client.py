from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.core.config import LLMConfig
from app.core.llm import LLMClient, LLMClientError, normalize_json_schema


def test_llm_client_calls_litellm():
    config = LLMConfig(
        model="reflection/beem",
        temperature=0,
        max_tokens=500,
    )

    client = LLMClient(config)

    fake_response = SimpleNamespace(
        model="reflection/beem",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="Hello WealthPilot"),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=5,
        ),
    )

    with patch("app.core.llm.litellm.completion", return_value=fake_response) as mock:
        result = client.complete([{"role": "user", "content": "Hello"}])

    assert result.content == "Hello WealthPilot"
    assert result.prompt_tokens == 10
    assert result.completion_tokens == 5
    assert result.model == "reflection/beem"
    assert result.latency_ms >= 0

    mock.assert_called_once()

    call_kwargs = mock.call_args.kwargs
    assert call_kwargs["model"] == "openai/reflection/beem"
    assert call_kwargs["temperature"] == 0
    assert call_kwargs["max_tokens"] == 500


def test_llm_client_wraps_provider_errors():
    config = LLMConfig(model="reflection/beem")
    client = LLMClient(config)

    with patch(
        "app.core.llm.litellm.completion",
        side_effect=RuntimeError("Provider unavailable"),
    ):
        with pytest.raises(LLMClientError):
            client.complete([{"role": "user", "content": "Hello"}])


def test_llm_client_rejects_empty_response():
    config = LLMConfig(model="reflection/beem")
    client = LLMClient(config)

    fake_response = SimpleNamespace(
        model="reflection/beem",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=None),
                finish_reason="stop",
            )
        ],
        usage=None,
    )

    with patch(
        "app.core.llm.litellm.completion",
        return_value=fake_response,
    ):
        with pytest.raises(LLMClientError, match="empty or non-text"):
            client.complete([{"role": "user", "content": "Hello"}])


def test_llm_client_passes_optional_parameters():
    config = LLMConfig(
        model="reflection/beem",
        api_key="test-key",
        api_base="https://example.com",
    )

    client = LLMClient(config)

    fake_response = SimpleNamespace(
        model="reflection/beem",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="OK"),
                finish_reason="stop",
            )
        ],
        usage=None,
    )

    response_format = {"type": "json_object"}

    with patch(
        "app.core.llm.litellm.completion",
        return_value=fake_response,
    ) as mock:
        client.complete(
            [{"role": "user", "content": "Hello"}],
            response_format=response_format,
        )

    kwargs = mock.call_args.kwargs

    assert kwargs["api_key"] == "test-key"
    assert kwargs["api_base"] == "https://example.com"
    assert kwargs["response_format"] == response_format


def test_gemini_does_not_receive_temperature():
    config = LLMConfig(
        model="gemini/gemini-test",
        temperature=0,
    )

    client = LLMClient(config)
    fake_response = SimpleNamespace(
        model="gemini/gemini-test",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="Hello!"),
                finish_reason="stop",
            )
        ],
        usage=None,
    )
    with patch(
        "app.core.llm.litellm.completion",
        return_value=fake_response,
    ) as mock:
        client.complete([{"role": "user", "content": "Hello"}])

    assert "temperature" not in mock.call_args.kwargs


def test_normalize_json_schema_removes_exclusive_minimum():
    schema = {
        "type": "object",
        "properties": {
            "annual_revenue_inr": {
                "anyOf": [
                    {
                        "type": "number",
                        "exclusiveMinimum": 0,
                    },
                    {"type": "null"},
                ]
            }
        },
    }

    normalized = normalize_json_schema(schema)

    revenue_schema = normalized["properties"]["annual_revenue_inr"]
    number_schema = revenue_schema["anyOf"][0]

    assert "exclusiveMinimum" not in number_schema
    assert normalized["required"] == ["annual_revenue_inr"]

    # Original schema must remain unchanged.
    assert "exclusiveMinimum" in (
        schema["properties"]["annual_revenue_inr"]["anyOf"][0]
    )


def test_llm_client_returns_tool_calls_without_text_content():
    config = LLMConfig(model="reflection/beem")
    client = LLMClient(config)

    fake_response = SimpleNamespace(
        model="reflection/beem",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    tool_calls=[
                        SimpleNamespace(
                            id="call_123",
                            function=SimpleNamespace(
                                name="calculate_dscr",
                                arguments=(
                                    '{"ebitda_inr": 1000000,'
                                    '"existing_annual_debt_service_inr": 100000,'
                                    '"proposed_loan_amount_inr": 500000,'
                                    '"tenor_months": 36}'
                                ),
                            ),
                        )
                    ],
                ),
                finish_reason="tool_calls",
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=50,
        ),
    )

    tools = [
        {
            "type": "function",
            "function": {
                "name": "calculate_dscr",
                "description": "Calculate DSCR",
                "parameters": {
                    "type": "object",
                    "properties": {},
                },
            },
        }
    ]

    with patch(
        "app.core.llm.litellm.completion",
        return_value=fake_response,
    ) as mock:
        result = client.complete(
            [{"role": "user", "content": "Calculate DSCR"}],
            tools=tools,
            tool_choice="auto",
        )

    assert result.content is None
    assert len(result.tool_calls) == 1

    tool_call = result.tool_calls[0]

    assert tool_call.id == "call_123"
    assert tool_call.name == "calculate_dscr"
    assert '"tenor_months": 36' in tool_call.arguments

    kwargs = mock.call_args.kwargs
    assert kwargs["tools"] == tools
    assert kwargs["tool_choice"] == "auto"


def test_llm_client_supports_text_and_tool_calls_together():
    config = LLMConfig(model="reflection/beem")
    client = LLMClient(config)

    fake_response = SimpleNamespace(
        model="reflection/beem",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="I will calculate the DSCR.",
                    tool_calls=[
                        SimpleNamespace(
                            id="call_456",
                            function=SimpleNamespace(
                                name="calculate_dscr",
                                arguments="{}",
                            ),
                        )
                    ],
                ),
                finish_reason="tool_calls",
            )
        ],
        usage=None,
    )

    with patch(
        "app.core.llm.litellm.completion",
        return_value=fake_response,
    ):
        result = client.complete(
            [{"role": "user", "content": "Assess this application"}]
        )

    assert result.content == "I will calculate the DSCR."
    assert len(result.tool_calls) == 1


def test_llm_client_rejects_empty_response_without_tool_calls():
    config = LLMConfig(model="reflection/beem")
    client = LLMClient(config)

    fake_response = SimpleNamespace(
        model="reflection/beem",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    tool_calls=None,
                ),
                finish_reason="stop",
            )
        ],
        usage=None,
    )

    with patch(
        "app.core.llm.litellm.completion",
        return_value=fake_response,
    ):
        with pytest.raises(LLMClientError, match="empty or non-text content"):
            client.complete(messages=[{"role": "user", "content": "Hello"}])


def test_direct_mode_routes_vercel_model_through_openai_compatible_adapter():
    config = LLMConfig(
        model="google/gemini-2.5-flash-lite",
        api_key="vercel-test-key",
        api_base="https://ai-gateway.vercel.sh/v1",
        llm_mode="direct",
    )
    client = LLMClient(config)
    fake_response = SimpleNamespace(
        model="google/gemini-2.5-flash-lite",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="Hello from Vercel"),
                finish_reason="stop",
            )
        ],
        usage=None,
    )

    with patch(
        "app.core.llm.litellm.completion",
        return_value=fake_response,
    ) as mock:
        result = client.complete([{"role": "user", "content": "Hello"}])

    assert result.content == "Hello from Vercel"
    kwargs = mock.call_args.kwargs
    assert kwargs["model"] == "openai/google/gemini-2.5-flash-lite"
    assert kwargs["use_litellm_proxy"] is False
    assert kwargs["api_base"] == "https://ai-gateway.vercel.sh/v1"
    assert kwargs["api_key"] == "vercel-test-key"
    assert kwargs["num_retries"] == 0


def test_gateway_mode_routes_proxy_alias_through_openai_compatible_adapter():
    config = LLMConfig(
        model="wealthpilot-gemini",
        api_key="proxy-test-key",
        api_base="https://litellm.example.test",
        llm_mode="gateway",
    )
    client = LLMClient(config)
    fake_response = SimpleNamespace(
        model="wealthpilot-gemini",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="Hello from proxy"),
                finish_reason="stop",
            )
        ],
        usage=None,
    )

    with patch(
        "app.core.llm.litellm.completion",
        return_value=fake_response,
    ) as mock:
        result = client.complete([{"role": "user", "content": "Hello"}])

    assert result.content == "Hello from proxy"
    kwargs = mock.call_args.kwargs
    assert kwargs["model"] == "wealthpilot-gemini"
    assert kwargs["use_litellm_proxy"] is True
    assert kwargs["api_base"] == "https://litellm.example.test"
    assert kwargs["api_key"] == "proxy-test-key"


def test_transient_http_statuses_are_retryable_but_client_errors_are_not():
    from app.core.llm import is_transient_error

    class ProviderError(Exception):
        def __init__(self, status_code):
            super().__init__("provider error")
            self.status_code = status_code

    assert is_transient_error(ProviderError(503))
    assert is_transient_error(ProviderError(429))
    assert not is_transient_error(ProviderError(401))
    assert not is_transient_error(ProviderError(400))


def test_config_defaults_to_vercel_ai_gateway(monkeypatch):
    from app.core.config import (
        DEFAULT_VERCEL_MODEL,
        VERCEL_AI_GATEWAY_BASE_URL,
    )

    for name in (
        "LLM_MODE",
        "LLM_MODEL",
        "LLM_API_BASE",
        "LLM_API_KEY",
        "LLM_TEMPERATURE",
        "LLM_MAX_TOKENS",
        "LLM_TIMEOUT",
    ):
        monkeypatch.delenv(name, raising=False)

    config = LLMConfig.from_env()

    assert config.llm_mode == "direct"
    assert config.model == DEFAULT_VERCEL_MODEL
    assert config.api_base == VERCEL_AI_GATEWAY_BASE_URL


def test_gateway_config_normalizes_proxy_root_url(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "gateway")
    monkeypatch.setenv("LLM_MODEL", "wealthpilot-gemini")
    monkeypatch.setenv("LLM_API_BASE", "https://litellm.example.test/v1/")
    monkeypatch.setenv("LLM_API_KEY", "proxy-test-key")

    config = LLMConfig.from_env()

    assert config.llm_mode == "gateway"
    assert config.api_base == "https://litellm.example.test"
