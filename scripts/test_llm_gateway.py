from dotenv import load_dotenv

from app.core.config import LLMConfig
from app.core.llm import LLMClient

load_dotenv()

config = LLMConfig.from_env()
client = LLMClient(config)

result = client.complete([
    {
        "role": "system",
        "content": "You are a financial data extraction assistant."
    },
    {
        "role": "user",
        "content": "Extract the business name and annual revenue from: "
                   "Acme Industries has annual revenue of INR 85000000. "
                   "Return a concise response."
    }
])

print("Model:", result.model)
print("Response:", result.content)
print("Prompt tokens:", result.prompt_tokens)
print("Completion tokens:", result.completion_tokens)
print("Latency:", round(result.latency_ms, 2), "ms")