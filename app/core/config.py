import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class LLMConfig:
    model: str
    temperature: float = 0.0
    max_tokens: int | None = None
    timeout: int = 60
    api_key: str | None = field(default=None, repr=False)
    api_base: str | None = None
    llm_mode: str = "direct"

    @classmethod
    def from_env(cls) -> "LLMConfig":
        model = os.getenv("LLM_MODEL")

        if not model:
            raise ValueError("LLM_MODEL environment variable is required")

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
            api_base=os.getenv("LLM_API_BASE"),
            llm_mode=os.getenv("LLM_MODE", "direct"),
        )
