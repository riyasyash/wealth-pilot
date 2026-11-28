import pytest
from app.core.config import LLMConfig


def test_gateway_config_requires_model(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "gateway")
    monkeypatch.setenv("LLM_API_BASE", "https://proxy.example.test")
    monkeypatch.delenv("LLM_MODEL", raising=False)

    with pytest.raises(ValueError, match="LLM_MODEL"):
        LLMConfig.from_env()


def test_config_loads_environment_variables(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "direct")
    monkeypatch.setenv("LLM_MODEL", "gemini/gemini-test")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.2")
    monkeypatch.setenv("LLM_MAX_TOKENS", "1000")
    monkeypatch.setenv("LLM_TIMEOUT", "30")
    monkeypatch.setenv("LLM_API_BASE", "https://example.com")

    config = LLMConfig.from_env()

    assert config.model == "gemini/gemini-test"
    assert config.api_key == "test-key"
    assert config.temperature == 0.2
    assert config.max_tokens == 1000
    assert config.timeout == 30
    assert config.api_base == "https://example.com"


def test_config_uses_defaults(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "direct")
    monkeypatch.setenv("LLM_MODEL", "gemini/gemini-test")

    for key in [
        "LLM_API_KEY",
        "LLM_TEMPERATURE",
        "LLM_MAX_TOKENS",
        "LLM_TIMEOUT",
        "LLM_API_BASE",
    ]:
        monkeypatch.delenv(key, raising=False)

    config = LLMConfig.from_env()

    assert config.temperature == 0
    assert config.timeout == 60
    assert config.api_key is None
    assert config.api_base == "https://ai-gateway.vercel.sh/v1"