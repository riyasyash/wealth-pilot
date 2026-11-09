from dotenv import load_dotenv

from app.core.config import LLMConfig
from app.core.llm import LLMClient
from app.agents.intake import IntakeAgent
from app.core.reporting import save_report
from app.domain.models import IntakeChannel

load_dotenv()

config = LLMConfig.from_env()
client = LLMClient(config)
agent = IntakeAgent(client)

application_text = """
Acme Industries is a light engineering company based in Pune.

The company has been operating for 5 years. It manufactures
industrial components and is seeking a loan of INR 50 lakh
for purchasing new machinery.

The requested repayment period is 36 months.

Its annual revenue is INR 1.2 crore and EBITDA is INR 20 lakh.
Existing debt is INR 10 lakh, with annual debt servicing of
INR 3 lakh.

Current assets are INR 50 lakh and current liabilities are
INR 20 lakh. The company offers collateral valued at INR 60 lakh.
"""

result = agent.extract(
    application_text=application_text,
    application_id="ASH-APP-001",
    applicant_id="ASH-CUST-001",
    channel=IntakeChannel.WEB_FORM,
)

print("\n=== WEALTHPILOT INTAKE RESULT ===")
print(result.model_dump_json(indent=2))
print("\nExtraction attempts:", result.extraction_metadata.attempts)
print("Extraction model:", result.extraction_metadata.model)

model_slug = config.model.replace("/", "_").replace(".", "_")
save_report(
    result,
    f"{model_slug}_complete.json",
)