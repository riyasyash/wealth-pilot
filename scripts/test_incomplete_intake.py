from dotenv import load_dotenv

from app.core.config import LLMConfig
from app.core.llm import LLMClient
from app.agents.intake import IntakeAgent, IncompleteApplicationError
from app.core.reporting import save_report
from app.domain.models import IntakeChannel

load_dotenv()

config = LLMConfig.from_env()
client = LLMClient(config)
agent = IntakeAgent(client)

application_text = """
Acme Industries is a light engineering company in Pune.

The company requests INR 50 lakh for purchasing machinery.
It has been operating for 5 years.

The requested repayment period is 36 months.

Annual revenue is INR 1.2 crore.
EBITDA is INR 20 lakh.

The applicant has not disclosed existing debt, annual debt service,
current assets, current liabilities or collateral value.
"""

try:
    result = agent.extract(
        application_text=application_text,
        application_id="ASH-APP-002",
        applicant_id="ASH-CUST-002",
        channel=IntakeChannel.WEB_FORM,
    )

    print("\n=== INCOMPLETE INTAKE RESULT ===")
    print(result.model_dump_json(indent=2))

    print("\nMissing financial fields:")
    for field in result.missing_financial_fields:
        print("-", field)

    print(
        "\nFinancial information complete:",
        result.financial_information_complete,
    )
    model_slug = config.model.replace("/", "_").replace(".", "_")
    save_report(
        result,
        f"{model_slug}_incomplete.json",
    )

except IncompleteApplicationError as exc:
    print("\n=== APPLICATION REQUIRES MORE INFORMATION ===")
    print(exc)
