import json
import logging
from collections.abc import Callable

from app.core.llm import LLMClient, LLMClientError
from app.domain.external_data_models import (
    CreditBureauLookupInput,
    CreditBureauReport,
)
from app.domain.policy_models import PolicyBundle
from app.domain.underwriting_models import (
    RiskAnalysis,
    UnderwritingRequest,
)
from app.policies.loader import load_policy_bundle
from app.prompts.underwriting import SYSTEM_PROMPT
from app.services.underwriting_rules import evaluate_underwriting_rules
from app.tools import external_data
from app.tools.external_data import ExternalDataToolError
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
        policies: PolicyBundle | None = None,
        bureau_lookup: (
            Callable[[CreditBureauLookupInput], CreditBureauReport] | None
        ) = None,
        max_rounds: int = MAX_LLM_ROUNDS,
        max_tool_calls: int = MAX_TOOL_CALLS,
    ):
        if not 1 <= max_rounds <= MAX_LLM_ROUNDS:
            raise ValueError(f"max_rounds must be between 1 and {MAX_LLM_ROUNDS}")

        if not 1 <= max_tool_calls <= MAX_TOOL_CALLS:
            raise ValueError(f"max_tool_calls must be between 1 and {MAX_TOOL_CALLS}")

        self.llm = llm
        self.registry = registry or ToolRegistry()
        self.policies = policies or load_policy_bundle()
        self.bureau_lookup = bureau_lookup or external_data.get_credit_bureau_report
        self.max_rounds = max_rounds
        self.max_tool_calls = max_tool_calls

    def analyze(self, request: UnderwritingRequest) -> RiskAnalysis:
        """Run LLM-assisted analysis and attach authoritative policy findings."""

        # Deterministic evaluation happens independently of LLM tool selection.
        policy_result = self._evaluate_policies(request)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": self._build_request_prompt(request, policy_result),
            },
        ]

        tool_schemas = self.registry.get_tool_schemas()
        executed_tool_calls = 0
        executed_tool_results = {}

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

                        # Record only successfully executed tool results.
                        if result.get("ok") is True:
                            executed_tool_results[call.id] = {
                                "tool_name": call.name,
                                "data": result["data"],
                            }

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
                analysis = RiskAnalysis.model_validate_json(response.content)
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

            # Never accept policy_checks generated by the LLM.
            # Reconstruct the validated response using application-owned results.
            validated_evidence = self._validate_evidence(
                analysis.evidence,
                executed_tool_results,
            )

            # Both policy checks and evidence are application-controlled.
            result_payload = analysis.model_dump()

            result_payload["policy_checks"] = [
                check.model_dump() for check in policy_result.checks
            ]

            result_payload["evidence"] = [
                item.model_dump() for item in validated_evidence
            ]

            return RiskAnalysis.model_validate(result_payload)

        raise UnderwritingAgentError(
            "The underwriting analysis exceeded its maximum LLM rounds."
        )

    def _evaluate_policies(self, request: UnderwritingRequest):
        bureau_report = None

        try:
            bureau_report = self.bureau_lookup(
                CreditBureauLookupInput(
                    applicant_id=request.applicant_id,
                )
            )
        except ExternalDataToolError as exc:
            # Missing or unavailable bureau evidence is not a passing result.
            logger.warning(
                "Bureau evidence unavailable for policy evaluation: "
                "applicant_id=%s error_code=%s",
                request.applicant_id,
                exc.code,
            )
        except Exception as exc:
            logger.exception(
                "Unexpected bureau lookup failure: error_type=%s",
                type(exc).__name__,
            )
            raise UnderwritingAgentError(
                "The underwriting policy evaluation could not be completed."
            ) from exc

        try:
            return evaluate_underwriting_rules(
                request=request,
                policies=self.policies,
                bureau_report=bureau_report,
            )
        except Exception as exc:
            logger.exception(
                "Deterministic policy evaluation failed: error_type=%s",
                type(exc).__name__,
            )
            raise UnderwritingAgentError(
                "The underwriting policy evaluation could not be completed."
            ) from exc

    @staticmethod
    def _build_request_prompt(request, policy_result) -> str:
        # Explicit allowlist: never serialize arbitrary request dictionaries.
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
            "export_receivables_usd": str(request.export_receivables_usd),
        }

        policy_context = {
            "applicant_id": policy_result.applicant_id,
            "checks": [check.model_dump() for check in policy_result.checks],
        }

        return (
            "Assess the following validated underwriting request. "
            "Retrieve the credit-bureau report and bank-statement evidence. "
            "Calculate DSCR using the supplied financial inputs. "
            "After obtaining the DSCR result, calculate monthly EMI, "
            "total repayment and interest using its assessment_rate_pct. "
            "If export_receivables_usd is greater than zero, convert that "
            "amount from USD to INR using the configured reference rates. "
            "Do not call tools when required inputs are unavailable. "
            "Do not infer missing values.\n\n"
            "<underwriting_request>\n"
            f"{json.dumps(payload, indent=2)}\n"
            "</underwriting_request>\n\n"
            "<deterministic_policy_findings>\n"
            f"{json.dumps(policy_context, indent=2)}\n"
            "</deterministic_policy_findings>\n\n"
            "The deterministic policy findings are application-generated. "
            "Do not modify, reinterpret, or contradict their statuses. "
            "Explain their implications in your narrative. "
            "The application will attach the authoritative findings "
            "to the final response independently."
        )

    @staticmethod
    def _resolve_evidence_path(data, path: str):
        """Resolve a dot-separated path inside a successful tool result."""

        parts = path.split(".")

        if not parts or any(not part for part in parts):
            raise UnderwritingAgentError(
                "The model cited an invalid evidence field path."
            )

        current = data

        for part in parts:
            if isinstance(current, dict) and part in current:
                current = current[part]

            elif isinstance(current, list) and part.isdigit():
                index = int(part)

                if index >= len(current):
                    raise UnderwritingAgentError(
                        "The model cited an unavailable evidence field."
                    )

                current = current[index]

            else:
                raise UnderwritingAgentError(
                    "The model cited an evidence field that does not exist."
                )

        if isinstance(current, (dict, list)) or current is None:
            raise UnderwritingAgentError(
                "Evidence must reference a concrete returned value."
            )

        return current

    @classmethod
    def _validate_evidence(cls, evidence, executed_tool_results):
        """Verify every citation and derive its finding from actual tool data."""

        validated = []

        for item in evidence:
            execution = executed_tool_results.get(item.tool_call_id)

            if execution is None:
                raise UnderwritingAgentError(
                    "The model cited a tool call that was not successfully executed."
                )

            if execution["tool_name"] != item.tool_name:
                raise UnderwritingAgentError(
                    "The cited tool name does not match the executed tool."
                )

            value = cls._resolve_evidence_path(
                execution["data"],
                item.source,
            )

            # Never trust the model's free-form description of the value.
            canonical_finding = (
                f"{item.source} = "
                f"{json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)}"
            )

            validated.append(item.model_copy(update={"finding": canonical_finding}))

        return validated
