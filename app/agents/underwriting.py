import json
import logging

from app.core.llm import LLMClient, LLMClientError
from app.domain.underwriting_models import (
    RiskAnalysis,
    UnderwritingRequest,
)
from app.prompts.underwriting import SYSTEM_PROMPT
from app.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

MAX_LLM_ROUNDS = 5
MAX_TOOL_CALLS = 8


class UnderwritingAgentError(Exception):
    """Raised when underwriting analysis cannot complete safely."""


class UnderwritingAgent:
    def __init__(
        self,
        llm: LLMClient,
        registry: ToolRegistry | None = None,
        *,
        max_rounds: int = MAX_LLM_ROUNDS,
        max_tool_calls: int = MAX_TOOL_CALLS,
    ):
        if not 1 <= max_rounds <= MAX_LLM_ROUNDS:
            raise ValueError(f"max_rounds must be between 1 and {MAX_LLM_ROUNDS}")

        if not 1 <= max_tool_calls <= MAX_TOOL_CALLS:
            raise ValueError(f"max_tool_calls must be between 1 and {MAX_TOOL_CALLS}")

        self.llm = llm
        self.registry = registry or ToolRegistry()
        self.max_rounds = max_rounds
        self.max_tool_calls = max_tool_calls

    def analyze(self, request: UnderwritingRequest) -> RiskAnalysis:
        """Run tool-assisted underwriting analysis and validate its output."""

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": self._build_request_prompt(request),
            },
        ]

        tool_schemas = self.registry.get_tool_schemas()
        executed_tool_calls = 0

        for round_number in range(1, self.max_rounds + 1):
            try:
                response = self.llm.complete(
                    messages,
                    tools=tool_schemas,
                    tool_choice="auto",
                )
            except LLMClientError:
                raise
            except Exception as exc:
                logger.exception(
                    "Underwriting LLM call failed: round=%d error_type=%s",
                    round_number,
                    type(exc).__name__,
                )
                raise UnderwritingAgentError(
                    "The underwriting analysis could not be completed."
                ) from exc

            tool_calls = response.tool_calls or ()

            if tool_calls:
                # Preserve the assistant tool-call message exactly enough
                # for the provider to associate each result with its call ID.
                messages.append(
                    {
                        "role": "assistant",
                        "content": response.content,
                        "tool_calls": [
                            {
                                "id": call.id,
                                "type": "function",
                                "function": {
                                    "name": call.name,
                                    "arguments": call.arguments,
                                },
                            }
                            for call in tool_calls
                        ],
                    }
                )

                for call in tool_calls:
                    if executed_tool_calls >= self.max_tool_calls:
                        result = {
                            "ok": False,
                            "error": {
                                "code": "TOOL_CALL_LIMIT_REACHED",
                                "message": (
                                    "The maximum number of tool executions "
                                    "has been reached."
                                ),
                            },
                        }
                    else:
                        executed_tool_calls += 1
                        result = self.registry.execute(
                            call.name,
                            call.arguments,
                        )

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": json.dumps(
                                result,
                                ensure_ascii=False,
                                default=str,
                            ),
                        }
                    )

                continue

            if not isinstance(response.content, str) or not response.content.strip():
                raise UnderwritingAgentError(
                    "The model returned neither tool calls nor a final analysis."
                )

            try:
                return RiskAnalysis.model_validate_json(response.content)
            except Exception as exc:
                logger.warning(
                    "Underwriting final response validation failed: "
                    "round=%d error_type=%s",
                    round_number,
                    type(exc).__name__,
                )
                raise UnderwritingAgentError(
                    "The model did not return a valid RiskAnalysis response."
                ) from exc

        raise UnderwritingAgentError(
            "The underwriting analysis exceeded its maximum LLM rounds."
        )

    @staticmethod
    def _build_request_prompt(request: UnderwritingRequest) -> str:
        # Explicit allowlist: never serialize arbitrary request dictionaries.
        # The schema itself excludes names, city, location and language.
        payload = {
            "applicant_id": request.applicant_id,
            "sector": request.sector.value,
            "requested_amount_inr": str(request.requested_amount_inr),
            "requested_tenor_months": request.requested_tenor_months,
            "annual_revenue_inr": str(request.annual_revenue_inr),
            "ebitda_inr": str(request.ebitda_inr),
            "existing_debt_inr": str(request.existing_debt_inr),
            "existing_annual_debt_service_inr": str(
                request.existing_annual_debt_service_inr
            ),
            "current_assets_inr": str(request.current_assets_inr),
            "current_liabilities_inr": str(request.current_liabilities_inr),
            "months_operating": request.months_operating,
            "statement_start_month": request.statement_start_month,
            "statement_end_month": request.statement_end_month,
        }

        return (
            "Assess the following validated underwriting request. "
            "Retrieve bureau and bank statement evidence, calculate DSCR, "
            "and use other tools only when relevant. "
            "Do not infer missing values.\n\n"
            "<underwriting_request>\n"
            f"{json.dumps(payload, indent=2)}\n"
            "</underwriting_request>"
        )
