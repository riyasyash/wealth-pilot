import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()

VERCEL_AI_GATEWAY_BASE_URL = "https://ai-gateway.vercel.sh/v1"
DEFAULT_VERCEL_MODEL = "google/gemini-2.5-flash-lite"


@dataclass(frozen=True)
class LLMConfig:
    model: str
    temperature: float = 0.0
    max_tokens: int | None = None
    timeout: int = 60
    api_key: str | None = field(default=None, repr=False)
    api_base: str | None = None
    llm_mode: str = "direct"
    fallback_model: str | None = None
    fallback_llm_mode: str | None = None
    fallback_api_base: str | None = None
    fallback_api_key: str | None = field(default=None, repr=False)

    @classmethod
    def from_env(cls) -> "LLMConfig":
        llm_mode = os.getenv("LLM_MODE", "direct").strip().lower()
        if llm_mode not in {"direct", "gateway"}:
            raise ValueError(
                "LLM_MODE must be either 'direct' (Vercel AI Gateway) "
                "or 'gateway' (LiteLLM Proxy)"
            )

        model = os.getenv("LLM_MODEL") or (
            DEFAULT_VERCEL_MODEL if llm_mode == "direct" else None
        )
        if not model:
            raise ValueError(
                "LLM_MODEL environment variable is required when LLM_MODE=gateway"
            )

        api_base = os.getenv("LLM_API_BASE") or (
            VERCEL_AI_GATEWAY_BASE_URL if llm_mode == "direct" else None
        )
        if not api_base:
            raise ValueError(
                "LLM_API_BASE is required when LLM_MODE=gateway; "
                "set it to your LiteLLM Proxy root URL (without /v1)"
            )
        if llm_mode == "gateway" and api_base.rstrip("/").endswith("/v1"):
            # LiteLLM's SDK provider expects the proxy root, not its /v1 path.
            api_base = api_base.rstrip("/")[:-3]

        return cls(
            model=model,
            temperature=float(os.getenv("LLM_TEMPERATURE", "0")),
            max_tokens=(
                int(os.environ["LLM_MAX_TOKENS"])
                if os.getenv("LLM_MAX_TOKENS")
                else None
            ),
            timeout=int(os.getenv("LLM_TIMEOUT", "60")),
            api_key=os.getenv("LLM_API_KEY"),
            api_base=api_base.rstrip("/"),
            llm_mode=llm_mode,
            fallback_model=os.getenv("LLM_FALLBACK_MODEL") or None,
            fallback_llm_mode=(
                os.getenv("LLM_FALLBACK_MODE", "").strip().lower() or None
            ),
            fallback_api_base=os.getenv("LLM_FALLBACK_API_BASE") or None,
            fallback_api_key=os.getenv("LLM_FALLBACK_API_KEY") or None,
        )
