import json
import logging
import re
from collections.abc import Callable, Mapping, Sequence

from app.core.llm import LLMClient, LLMClientError
from app.domain.external_data_models import (
    BankStatementAnalysis,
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
from app.domain.evidence_models import EvidenceSufficiency
from app.services.evidence_sufficiency import evaluate_evidence_sufficiency
from app.services.mcp_gateway import MCPGatewayError
from app.services.rationale import build_canonical_rationale

logger = logging.getLogger(__name__)

MAX_LLM_ROUNDS = 7
MAX_TOOL_CALLS = 8
DEFAULT_REQUIRED_TOOL_NAMES = frozenset(
    {
        "calculate_dscr",
        "calculate_loan_interest",
        "get_credit_bureau_report",
        "get_bank_statement_analysis",
    }
)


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
        required_tool_names: set[str] | None = None,
        enable_human_handoff: bool = False,
    ):
        if not 1 <= max_rounds <= MAX_LLM_ROUNDS:
            raise ValueError(f"max_rounds must be between 1 and {MAX_LLM_ROUNDS}")

        if not 1 <= max_tool_calls <= MAX_TOOL_CALLS:
            raise ValueError(f"max_tool_calls must be between 1 and {MAX_TOOL_CALLS}")

        self.llm = llm
        self.registry = registry or ToolRegistry()
        self.required_tool_names = set(
            DEFAULT_REQUIRED_TOOL_NAMES
            if required_tool_names is None
            else required_tool_names
        )

        unknown_required_tools = self.required_tool_names - set(self.registry.names)
        if unknown_required_tools:
            raise ValueError(
                "Required tools are not registered: "
                + ", ".join(sorted(unknown_required_tools))
            )
        self.policies = policies or load_policy_bundle()
        self.bureau_lookup = bureau_lookup or external_data.get_credit_bureau_report
        if enable_human_handoff and "request_human_review" not in self.registry.names:
            raise ValueError("Human hand-off is enabled but its tool is not registered")

        self.enable_human_handoff = enable_human_handoff
        self.max_rounds = max_rounds
        self.max_tool_calls = max_tool_calls

    def analyze(
        self,
        request: UnderwritingRequest,
        *,
        conversation_history: Sequence[Mapping[str, str]] | None = None,
    ) -> RiskAnalysis:
        """Run LLM-assisted analysis and attach authoritative policy findings."""

        # Deterministic evaluation happens independently of LLM tool selection.
        history_messages = self._validate_conversation_history(conversation_history)
        policy_result = self._evaluate_policies(request)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *history_messages,
            {
                "role": "user",
                "content": self._build_request_prompt(request, policy_result),
            },
        ]

        tool_schemas = self.registry.get_tool_schemas()
        executed_tool_calls = 0
        executed_tool_results = {}
        handoff_decision_checked = False
        human_review_handoff = None
        required_tool_names = set(self.required_tool_names)

        # DSCR requires both EBITDA and existing annual debt service.
        # Do not expose the calculation tool when either input is missing.
        if (
            request.ebitda_inr is None
            or request.existing_annual_debt_service_inr is None
        ):
            required_tool_names.discard("calculate_dscr")

        if request.export_receivables_usd > 0:
            if "convert_currency" not in self.registry.names:
                raise UnderwritingAgentError(
                    "Currency conversion is required but the tool is unavailable."
                )
            required_tool_names.add("convert_currency")

        for round_number in range(1, self.max_rounds + 1):
            try:
                completed_tool_names = {
                    execution["tool_name"]
                    for execution in executed_tool_results.values()
                }

                pending_tool_names = required_tool_names - completed_tool_names

                available_tools = [
                    schema
                    for schema in tool_schemas
                    if schema["function"]["name"] in pending_tool_names
                ]

                if available_tools:
                    response = self.llm.complete(
                        messages,
                        tools=available_tools,
                        tool_choice="required",
                    )
                else:
                    evidence_sufficiency = self._evaluate_evidence_sufficiency(
                        request,
                        executed_tool_results,
                    )

                    messages.append(
                        {
                            "role": "user",
                            "content": self._build_evidence_manifest(
                                executed_tool_results,
                                evidence_sufficiency,
                            ),
                        }
                    )

                    if self.enable_human_handoff and not handoff_decision_checked:
                        handoff_schema = next(
                            schema
                            for schema in tool_schemas
                            if schema["function"]["name"] == "request_human_review"
                        )
                        # Partial source coverage is not relabelled as
                        # insufficient, but it is not safe for autonomous completion:
                        # require an explicit human-review hand-off for both limited
                        # and insufficient evidence.
                        mandatory_handoff = evidence_sufficiency.status in {
                            "limited",
                            "insufficient",
                        }
                        handoff_response = self.llm.complete(
                            messages,
                            tools=[handoff_schema],
                            tool_choice="auto",
                        )

                        # Keep the first hand-off decision model-selected. If the
                        # application requires review and the analyst declines, give
                        # it one explicit retry, then fail closed.
                        if mandatory_handoff and not handoff_response.tool_calls:
                            if handoff_response.content:
                                messages.append(
                                    {
                                        "role": "assistant",
                                        "content": handoff_response.content,
                                    }
                                )
                            messages.append(
                                {
                                    "role": "user",
                                    "content": (
                                        "MANDATORY SAFETY ESCALATION: the application "
                                        f"has determined that evidence sufficiency is "
                                        f"'{evidence_sufficiency.status}'. You must invoke "
                                        "the request_human_review tool now with "
                                        "reason_code='insufficient_evidence' and a "
                                        "concise explanation of the evidence limitation. "
                                        "Do not return a final risk analysis without "
                                        "requesting human review."
                                    ),
                                }
                            )
                            handoff_response = self.llm.complete(
                                messages,
                                tools=[handoff_schema],
                                tool_choice="auto",
                            )

                        handoff_decision_checked = True

                        if mandatory_handoff and not handoff_response.tool_calls:
                            raise UnderwritingAgentError(
                                "Mandatory human review was not requested despite "
                                f"{evidence_sufficiency.status} evidence."
                            )

                        if handoff_response.tool_calls:
                            assistant_message = {
                                "role": "assistant",
                                "content": handoff_response.content,
                                "tool_calls": [
                                    {
                                        "id": call.id,
                                        "type": "function",
                                        "function": {
                                            "name": call.name,
                                            "arguments": call.arguments,
                                        },
                                    }
                                    for call in handoff_response.tool_calls
                                ],
                            }
                            if handoff_response.reasoning_content is not None:
                                assistant_message["reasoning_content"] = (
                                    handoff_response.reasoning_content
                                )
                            messages.append(assistant_message)

                            for index, call in enumerate(handoff_response.tool_calls):
                                if index > 0 or call.name != "request_human_review":
                                    result = {
                                        "ok": False,
                                        "error": {
                                            "code": "HANDOFF_TOOL_NOT_ALLOWED",
                                            "message": (
                                                "Only one request_human_review call is "
                                                "allowed in this hand-off step."
                                            ),
                                        },
                                    }
                                    if index == 0:
                                        human_review_handoff = {
                                            "requested": True,
                                            "reason_code": "analyst_uncertainty",
                                            "reason": (
                                                "The analyst requested human review, but "
                                                "the hand-off tool call was not permitted."
                                            ),
                                        }
                                elif executed_tool_calls >= self.max_tool_calls:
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
                                    human_review_handoff = {
                                        "requested": True,
                                        "reason_code": "analyst_uncertainty",
                                        "reason": (
                                            "The analyst requested human review, but the "
                                            "tool execution limit was reached."
                                        ),
                                    }
                                else:
                                    executed_tool_calls += 1
                                    result = self.registry.execute(
                                        call.name,
                                        call.arguments,
                                    )
                                    if result.get("ok") is True:
                                        human_review_handoff = result["data"]
                                    elif call.name == "request_human_review":
                                        # A malformed hand-off request must not silently
                                        # become a non-review path.
                                        human_review_handoff = {
                                            "requested": True,
                                            "reason_code": "analyst_uncertainty",
                                            "reason": (
                                                "The analyst requested human review, but "
                                                "the hand-off details could not be validated."
                                            ),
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

                    response = self.llm.complete(
                        messages,
                        response_format=_risk_analysis_response_format(),
                    )

            except (LLMClientError, UnderwritingAgentError):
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
                assistant_message = {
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

                # Some reasoning models require this metadata to be replayed
                # alongside their previous assistant tool-call message.
                if response.reasoning_content is not None:
                    assistant_message["reasoning_content"] = response.reasoning_content

                messages.append(assistant_message)

                for call in tool_calls:
                    rejected_before_execution = False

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
                        rejected_before_execution = True

                    else:
                        executed_tool_calls += 1

                        if (
                            call.name in self.registry.names
                            and call.name not in pending_tool_names
                        ):
                            result = {
                                "ok": False,
                                "error": {
                                    "code": "TOOL_NOT_PENDING",
                                    "message": (
                                        "This tool is not available at the current "
                                        "underwriting stage."
                                    ),
                                },
                            }
                            rejected_before_execution = True

                        else:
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

                    # Optional evaluation instrumentation for calls rejected
                    # before reaching ToolRegistry.execute().
                    if rejected_before_execution:
                        record_attempt = getattr(
                            self.registry,
                            "record_attempt",
                            None,
                        )

                        if callable(record_attempt):
                            record_attempt(
                                call.name,
                                call.arguments,
                                result,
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
            if "calculate_loan_interest" in pending_tool_names:
                # Loan-interest inputs are application-owned: principal and tenor
                # come from the validated request, while the assessment rate
                # comes from the successful DSCR result. Do not depend on the
                # model choosing this mandatory calculation tool.
                dscr_result = next(
                    (
                        execution["data"]
                        for execution in executed_tool_results.values()
                        if execution["tool_name"] == "calculate_dscr"
                    ),
                    None,
                )
                if dscr_result is None or dscr_result.get("assessment_rate_pct") is None:
                    raise UnderwritingAgentError(
                        "The required loan-interest calculation cannot run "
                        "without the validated DSCR assessment rate."
                    )

                application_tool_call_id = (
                    f"app_required_calculate_loan_interest_{round_number}"
                )
                interest_arguments = json.dumps(
                    {
                        "principal_inr": str(request.requested_amount_inr),
                        "annual_interest_rate_pct": str(
                            dscr_result["assessment_rate_pct"]
                        ),
                        "tenor_months": request.requested_tenor_months,
                    }
                )
                if executed_tool_calls >= self.max_tool_calls:
                    raise UnderwritingAgentError(
                        "The maximum number of tool executions has been reached."
                    )
                executed_tool_calls += 1
                interest_result = self.registry.execute(
                    "calculate_loan_interest",
                    interest_arguments,
                )

                messages.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": application_tool_call_id,
                                "type": "function",
                                "function": {
                                    "name": "calculate_loan_interest",
                                    "arguments": interest_arguments,
                                },
                            }
                        ],
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": application_tool_call_id,
                        "content": json.dumps(
                            interest_result,
                            ensure_ascii=False,
                            default=str,
                        ),
                    }
                )

                if interest_result.get("ok") is True:
                    executed_tool_results[application_tool_call_id] = {
                        "tool_name": "calculate_loan_interest",
                        "data": interest_result["data"],
                    }
                continue

            if pending_tool_names:
                raise UnderwritingAgentError(
                    "The model returned a final analysis before completing "
                    "all required tools: " + ", ".join(sorted(pending_tool_names))
                )
            if not isinstance(response.content, str) or not response.content.strip():
                raise UnderwritingAgentError(
                    "The model returned neither tool calls nor a final analysis."
                )

            try:
                json_content = extract_json_object(response.content)
                analysis = RiskAnalysis.model_validate_json(json_content)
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
            if evidence_sufficiency is None:
                raise UnderwritingAgentError("Evidence sufficiency was not evaluated.")

            risk_override_reason = None

            if evidence_sufficiency.status == "insufficient":
                analysis.risk_level = "unable_to_assess"
                risk_override_reason = (
                    "Unable to assess reliably because required evidence is missing "
                    "or its integrity could not be established."
                )

            elif (
                evidence_sufficiency.status == "limited"
                and analysis.risk_level == "low"
            ):
                analysis.risk_level = "unable_to_assess"
                risk_override_reason = (
                    "A low-risk classification cannot be supported because the "
                    "available evidence is incomplete."
                )

            canonical_rationale = build_canonical_rationale(
                risk_level=analysis.risk_level,
                policy_checks=policy_result.checks,
                evidence_sufficiency=evidence_sufficiency,
            )

            if risk_override_reason:
                canonical_rationale["summary"] = (
                    risk_override_reason + " " + canonical_rationale["summary"]
                )

            result_payload = analysis.model_dump()
            result_payload.update(canonical_rationale)
            result_payload["human_review_requested"] = human_review_handoff is not None
            result_payload["human_review_reason_code"] = (
                human_review_handoff.get("reason_code")
                if human_review_handoff is not None
                else None
            )
            result_payload["human_review_reason"] = (
                human_review_handoff.get("reason")
                if human_review_handoff is not None
                else None
            )

            result_payload["policy_checks"] = [
                check.model_dump() for check in policy_result.checks
            ]

            result_payload["evidence"] = [
                item.model_dump() for item in validated_evidence
            ]

            result_payload["evidence_sufficiency"] = evidence_sufficiency.model_dump()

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
        except (ExternalDataToolError, MCPGatewayError) as exc:
            # Missing or unavailable bureau evidence is not a passing result.
            logger.warning(
                "Bureau evidence unavailable for policy evaluation: "
                "applicant_id=%s error_type=%s",
                request.applicant_id,
                type(exc).__name__,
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

    def _build_request_prompt(self, request, policy_result) -> str:
        payload = {
            "applicant_id": request.applicant_id,
            "sector": request.sector.value,
            "requested_amount_inr": str(request.requested_amount_inr),
            "requested_tenor_months": request.requested_tenor_months,
            "annual_revenue_inr": (
                str(request.annual_revenue_inr)
                if request.annual_revenue_inr is not None
                else None
            ),
            "ebitda_inr": (
                str(request.ebitda_inr) if request.ebitda_inr is not None else None
            ),
            "existing_debt_inr": (
                str(request.existing_debt_inr)
                if request.existing_debt_inr is not None
                else None
            ),
            "existing_annual_debt_service_inr": (
                str(request.existing_annual_debt_service_inr)
                if request.existing_annual_debt_service_inr is not None
                else None
            ),
            "current_assets_inr": (
                str(request.current_assets_inr)
                if request.current_assets_inr is not None
                else None
            ),
            "current_liabilities_inr": (
                str(request.current_liabilities_inr)
                if request.current_liabilities_inr is not None
                else None
            ),
            "months_operating": request.months_operating,
            "statement_start_month": request.statement_start_month,
            "statement_end_month": request.statement_end_month,
            "export_receivables_usd": str(request.export_receivables_usd),
            "assessment_rate_pct": str(self.policies.limits.assessment_rate_pct),
        }

        policy_context = {
            "applicant_id": policy_result.applicant_id,
            "checks": [check.model_dump() for check in policy_result.checks],
        }

        instructions = [
            "Assess the available validated underwriting evidence.",
            "Do not invent missing facts or financial values.",
            "Do not cite or claim evidence from a tool that was not executed.",
            "Do not call a calculation tool when its required inputs are unavailable.",
            "Do not interpret missing values as zero.",
        ]

        if "get_credit_bureau_report" in self.required_tool_names:
            instructions.append("Retrieve and assess the credit-bureau report.")

        if "get_bank_statement_analysis" in self.required_tool_names:
            instructions.append("Retrieve and assess the bank-statement evidence.")

        if (
            request.ebitda_inr is not None
            and request.existing_annual_debt_service_inr is not None
            and "calculate_dscr" in self.required_tool_names
        ):
            instructions.append("Calculate DSCR using the supplied financial inputs.")

        if "calculate_loan_interest" in self.required_tool_names:
            instructions.append(
                "Calculate loan repayment and interest using the supplied "
                "assessment_rate_pct as annual_interest_rate_pct. "
                "Do not substitute a different interest rate."
            )

        if request.export_receivables_usd > 0:
            instructions.append(
                "Convert the supplied export receivables from USD to INR "
                "using configured reference rates."
            )

        return (
            " ".join(instructions)
            + "\n\n<underwriting_request>\n"
            + json.dumps(payload, indent=2)
            + "\n</underwriting_request>\n\n"
            + "<deterministic_policy_findings>\n"
            + json.dumps(policy_context, indent=2)
            + "\n</deterministic_policy_findings>\n\n"
            + "IMPORTANT EVIDENCE BOUNDARY: The deterministic policy findings "
            "above are application-generated context, NOT tool executions. "
            "Never cite their filenames, source paths, check IDs, or values "
            "as tool evidence. They must never appear in the evidence list. "
            "Only cite exact tool_call_id values and fields from successfully "
            "executed tools shown in the later EVIDENCE REFERENCE MANIFEST. "
            "If that manifest contains no successful tool executions, return "
            "an empty evidence list. The application attaches authoritative "
            "policy findings to the final response independently. "
            "The policy findings are authoritative: do not modify, reinterpret, "
            "or contradict their statuses, thresholds, or observed values. "
            "Explain their implications without treating them as tool evidence."
        )

    @staticmethod
    def _strip_evidence_envelope_prefixes(path: str) -> str:
        """Normalize known transport-envelope prefixes from model citations."""
        normalized = re.sub(r"\[(\d+)\]", r".\1", path)

        prefixes = ("content.data.", "content.", "data.")

        while True:
            for prefix in prefixes:
                if normalized.startswith(prefix):
                    normalized = normalized.removeprefix(prefix)
                    break
            else:
                return normalized

    @classmethod
    def _canonicalize_singleton_list_path(cls, data, path: str) -> str:
        """
        Normalize envelope prefixes and canonicalize singleton scalar lists.
        """
        normalized_path = cls._strip_evidence_envelope_prefixes(path)

        if "[" in normalized_path or "]" in normalized_path:
            return path

        parts = normalized_path.split(".")

        if not parts or any(not part for part in parts):
            return path

        current = data

        for part in parts:
            if isinstance(current, dict) and part in current:
                current = current[part]

            elif isinstance(current, list) and part.isdigit():
                index = int(part)

                if index >= len(current):
                    return path

                current = current[index]

            else:
                return path

        if (
            isinstance(current, list)
            and len(current) == 1
            and isinstance(current[0], (str, int, float, bool))
        ):
            return f"{normalized_path}.0"

        return normalized_path

    @staticmethod
    def _resolve_evidence_path(data, path: str):
        """Resolve a dot-separated path inside a successful tool result."""

        # Normalize list indexes: records[0] -> records.0
        path = UnderwritingAgent._strip_evidence_envelope_prefixes(path)

        # Reject unsupported or malformed bracket expressions.
        if "[" in path or "]" in path:
            raise UnderwritingAgentError(
                "The model cited an invalid evidence field path."
            )

        # Accept paths relative to either the envelope or inner data.
        if path.startswith("data."):
            path = path.removeprefix("data.")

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

        # A citation must resolve to a concrete value.
        # Empty lists are valid: they represent an explicitly absent finding,
        # e.g. duplicate_months=[].
        if current is None or isinstance(current, dict):
            raise UnderwritingAgentError(
                "Evidence citation must resolve to a non-null scalar or empty list. "
                f"path={path!r}, "
                f"value_type={type(current).__name__}, "
                f"value_preview={str(current)[:300]!r}"
            )

        if isinstance(current, list) and current:
            raise UnderwritingAgentError(
                "Evidence citation points to a non-empty list. "
                f"Use a specific element index. "
                f"path={path!r}, "
                f"list_length={len(current)}"
            )

        if not isinstance(current, (str, int, float, bool, list)):
            raise UnderwritingAgentError(
                "Evidence citation resolved to an unsupported value type. "
                f"path={path!r}, "
                f"value_type={type(current).__name__}"
            )

        return current

    @classmethod
    def _validate_evidence(cls, evidence, executed_tool_results):
        """Verify every citation and derive its finding from actual tool data."""

        validated = []

        for item in evidence:
            execution = executed_tool_results.get(item.tool_call_id)

            if execution is None:
                logger.warning(
                    "Invalid evidence reference: tool_call_id=%s tool_name=%s "
                    "source=%s available_tool_call_ids=%s",
                    item.tool_call_id,
                    item.tool_name,
                    item.source,
                    list(executed_tool_results.keys()),
                )
                raise UnderwritingAgentError(
                    "The model cited a tool call that was not successfully executed."
                )

            if execution["tool_name"] != item.tool_name:
                raise UnderwritingAgentError(
                    "The cited tool name does not match the executed tool."
                )

            source = cls._canonicalize_singleton_list_path(
                execution["data"],
                item.source,
            )

            if source != item.source:
                logger.info(
                    "Canonicalized singleton-list evidence citation: "
                    "tool_name=%s original_source=%s canonical_source=%s",
                    item.tool_name,
                    item.source,
                    source,
                )

            try:
                value = cls._resolve_evidence_path(
                    execution["data"],
                    source,
                )
            except UnderwritingAgentError:
                data = execution["data"]
                available_fields = (
                    sorted(data.keys())
                    if isinstance(data, dict)
                    else [type(data).__name__]
                )

                logger.warning(
                    "Invalid evidence field citation: "
                    "tool_name=%s tool_call_id=%s source=%s available_fields=%s",
                    item.tool_name,
                    item.tool_call_id,
                    item.source,
                    available_fields,
                )
                raise

            # Never trust the model's free-form description of the value.
            canonical_finding = (
                f"{source} = "
                f"{json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)}"
            )

            validated.append(
                item.model_copy(
                    update={
                        "source": source,
                        "finding": canonical_finding,
                    }
                )
            )

        return validated

    @staticmethod
    def _build_evidence_manifest(
        executed_tool_results: dict,
        evidence_sufficiency: EvidenceSufficiency | None = None,
    ) -> str:
        manifest = [
            {
                "tool_call_id": tool_call_id,
                "tool_name": execution["tool_name"],
            }
            for tool_call_id, execution in executed_tool_results.items()
        ]

        return (
            "EVIDENCE REFERENCE MANIFEST\n"
            "The following are the ONLY successful tool executions that may be cited.\n"
            "Use the exact tool_call_id and matching tool_name shown below.\n"
            "The source must be an exact field path in that execution's returned data.\n"
            "Never create, modify, or guess an ID.\n"
            "If a finding cannot be tied to one of these executions, do not cite it.\n\n"
            "CITATION RULES:\n"
            "- Prefer scalar leaf fields such as coverage_pct, coverage_status, "
            "available_month_count, and statement_count.\n"
            "- Never cite a dictionary or object as a whole.\n"
            "- Never cite a non-empty list as a whole.\n"
            "- For a non-empty list, cite a specific element using a numeric "
            "index, e.g. records.0 or duplicate_months.0.\n"
            "- For a nested field, continue the path after the index, "
            "e.g. records.0.transaction_date.\n"
            "- An empty list is valid evidence of an explicitly absent finding. "
            "Cite the list field itself only when its value is [].\n"
            "- Example: duplicate_months=[] may be cited as duplicate_months.\n"
            '- Example: duplicate_months=["2025-01"] must be cited as '
            "duplicate_months.0, never duplicate_months.\n"
            "- Use exact paths relative to the returned tool result.\n"
            "- Do not invent wrapper prefixes such as data. or result.\n"
            "- Never cite null values.\n"
            "- Every citation must resolve to an actual returned value.\n\n"
            f"{json.dumps(manifest, indent=2)}"
            "\n\nDETERMINISTIC EVIDENCE SUFFICIENCY\n"
            "These findings were generated by the application from successful "
            "tool results. They are authoritative. Do not modify or contradict them.\n"
            f"{evidence_sufficiency.model_dump_json(indent=2) if evidence_sufficiency else '{}'}"
        )

    @staticmethod
    def _evaluate_evidence_sufficiency(
        request: UnderwritingRequest,
        executed_tool_results: dict,
    ) -> EvidenceSufficiency:
        """Build sufficiency from successful, validated tool results."""

        def get_tool_data(tool_name: str):
            matches = [
                execution["data"]
                for execution in executed_tool_results.values()
                if execution["tool_name"] == tool_name
            ]

            if len(matches) > 1:
                raise UnderwritingAgentError(
                    f"Multiple successful executions found for {tool_name}."
                )

            return matches[0] if matches else None

        try:
            bureau_data = get_tool_data("get_credit_bureau_report")
            bank_data = get_tool_data("get_bank_statement_analysis")

            bureau_report = (
                CreditBureauReport.model_validate(bureau_data)
                if bureau_data is not None
                else None
            )

            bank_analysis = (
                BankStatementAnalysis.model_validate(bank_data)
                if bank_data is not None
                else None
            )

            return evaluate_evidence_sufficiency(
                applicant_id=request.applicant_id,
                bureau_report=bureau_report,
                bank_statement_analysis=bank_analysis,
            )

        except UnderwritingAgentError:
            raise
        except Exception as exc:
            logger.exception(
                "Evidence sufficiency evaluation failed: error_type=%s",
                type(exc).__name__,
            )
            raise UnderwritingAgentError(
                "Evidence sufficiency could not be evaluated safely."
            ) from exc

    @staticmethod
    def _validate_conversation_history(
        history: Sequence[Mapping[str, str]] | None,
    ) -> list[dict[str, str]]:
        """Accept only plain user/assistant messages from persisted history."""

        if history is None:
            return []

        if isinstance(history, (str, bytes)):
            raise ValueError("Conversation history must be a sequence of messages")

        validated: list[dict[str, str]] = []

        for index, message in enumerate(history):
            if not isinstance(message, Mapping):
                raise ValueError(
                    f"Conversation history message {index} must be a mapping"
                )

            role = message.get("role")
            content = message.get("content")

            if role not in ("user", "assistant"):
                raise ValueError(
                    f"Conversation history message {index} has an unsupported role"
                )

            if not isinstance(content, str) or not content.strip():
                raise ValueError(
                    f"Conversation history message {index} has empty content"
                )

            # Copy only the two permitted fields. Never replay tool metadata.
            validated.append(
                {
                    "role": role,
                    "content": content,
                }
            )

        return validated


def extract_json_object(content: str) -> str:
    """Extract a JSON object from raw JSON or a Markdown code fence."""

    content = content.strip()

    fenced = re.fullmatch(
        r"```(?:json)?\s*(.*?)\s*```",
        content,
        flags=re.IGNORECASE | re.DOTALL,
    )

    if fenced:
        content = fenced.group(1).strip()

    start = content.find("{")
    end = content.rfind("}")

    if start == -1 or end == -1 or end <= start:
        raise ValueError("No complete JSON object found in model response")

    return content[start : end + 1]


def _risk_analysis_response_format() -> dict:
    schema = RiskAnalysis.model_json_schema()

    # Policy checks are application-generated.
    # The model must never generate authoritative policy findings.
    schema["properties"].pop("policy_checks", None)
    schema["properties"].pop("evidence_sufficiency", None)
    schema["properties"].pop("human_review_requested", None)
    schema["properties"].pop("human_review_reason_code", None)
    schema["properties"].pop("human_review_reason", None)

    application_generated_fields = {
        "policy_checks",
        "evidence_sufficiency",
        "human_review_requested",
        "human_review_reason_code",
        "human_review_reason",
    }
    if "required" in schema:
        schema["required"] = [
            field
            for field in schema["required"]
            if field not in application_generated_fields
        ]

    return {
        "type": "json_schema",
        "json_schema": {
            "name": "risk_analysis",
            "description": (
                "Evidence-backed SME underwriting risk analysis. "
                "Not a lending decision."
            ),
            "strict": True,
            "schema": schema,
        },
    }


def _normalize_limitation(value: str) -> str:
    """Normalize limitation text for case- and whitespace-insensitive deduplication."""
    return " ".join(value.casefold().split()).rstrip(".; ")


def _merge_limitations(
    model_limitations: list[str],
    application_limitations: list[str],
) -> list[str]:
    """Merge limitations without duplicating application-generated findings."""
    merged = []
    seen = set()

    # Application-generated limitations take precedence.
    for limitation in application_limitations + model_limitations:
        normalized = _normalize_limitation(limitation)

        if normalized and normalized not in seen:
            seen.add(normalized)
            merged.append(limitation)

    return merged  # This return is essential.
