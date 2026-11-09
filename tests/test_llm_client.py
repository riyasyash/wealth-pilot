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
        result = client.complete([
            {"role": "user", "content": "Hello"}
        ])

    assert result.content == "Hello WealthPilot"
    assert result.prompt_tokens == 10
    assert result.completion_tokens == 5
    assert result.model == "reflection/beem"
    assert result.latency_ms >= 0

    mock.assert_called_once()

    call_kwargs = mock.call_args.kwargs
    assert call_kwargs["model"] == "reflection/beem"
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
            client.complete([
                {"role": "user", "content": "Hello"}
            ])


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
            client.complete([
                {"role": "user", "content": "Hello"}
            ])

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
        client.complete([
            {"role": "user", "content": "Hello"}
        ])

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