import json
import logging
from dataclasses import dataclass
from typing import Callable

from pydantic import BaseModel, ValidationError

from app.domain.external_data_models import (
    BankStatementLookupInput,
    CreditBureauLookupInput,
)
from app.domain.financial_models import (
    CalculateDSCRInput,
    CalculateLoanInterestInput,
    ConvertCurrencyInput,
)
from app.tools import external_data, financial

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    input_model: type[BaseModel]
    handler: Callable


class ToolRegistry:
    """Allowlisted, schema-validated execution of underwriting tools."""

    def __init__(self):
        self._tools = {
            tool.name: tool
            for tool in (
                ToolDefinition(
                    name="calculate_dscr",
                    description=(
                        "Calculate DSCR using EBITDA, existing annual debt service, proposed "
                        "loan amount and tenor. Uses the configured assessment interest rate. "
                        "Returns a JSON object containing ebitda_inr, existing_annual_debt_service_inr, "
                        "proposed_loan_amount_inr, tenor_months, assessment_rate_pct, "
                        "monthly_emi_inr, proposed_annual_debt_service_inr, "
                        "total_annual_debt_service_inr, dscr and currency."
                    ),
                    input_model=CalculateDSCRInput,
                    handler=financial.calculate_dscr,
                ),
                ToolDefinition(
                    name="calculate_loan_interest",
                    description=(
                        "Calculate EMI, total repayment and interest for a monthly "
                        "reducing-balance loan. Returns a JSON object containing principal_inr, "
                        "annual_interest_rate_pct, tenor_months, monthly_emi_inr, "
                        "total_repayment_inr, total_interest_inr, repayment_method and currency."
                    ),
                    input_model=CalculateLoanInterestInput,
                    handler=financial.calculate_loan_interest,
                ),
                ToolDefinition(
                    name="convert_currency",
                    description=(
                        "Convert a monetary amount using configured INR reference rates. "
                        "These are not live market rates. Returns a JSON object containing "
                        "original_amount, converted_amount, from_currency, to_currency, "
                        "rate and rate_as_of."
                    ),
                    input_model=ConvertCurrencyInput,
                    handler=financial.convert_currency,
                ),
                ToolDefinition(
                    name="get_credit_bureau_report",
                    description=(
                        "Retrieve raw credit-bureau attributes for an applicant. This tool "
                        "does not make a risk decision. Returns a JSON object containing "
                        "applicant_id, bureau_score, enquiries_last_6m, active_trade_lines, "
                        "dpd_30_last_12m, dpd_90_ever, written_off_amount_inr and report_pulled_on."
                    ),
                    input_model=CreditBureauLookupInput,
                    handler=external_data.get_credit_bureau_report,
                ),
                ToolDefinition(
                    name="get_bank_statement_analysis",
                    description=(
                        "Retrieve bank statement rows and explicit coverage information for "
                        "an applicant and month range. Inflows are not verified revenue. "
                        "Returns a JSON object containing applicant_id, start_month, end_month, "
                        "requested_month_count, available_month_count, statement_count, "
                        "coverage_pct, coverage_status, available_months, missing_months, "
                        "duplicate_months, records and data_quality_notes."
                    ),
                    input_model=BankStatementLookupInput,
                    handler=external_data.get_bank_statement_analysis,
                ),
            )
        }

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._tools)

    def get_tool_schemas(self) -> list[dict]:
        """Return provider-compatible function schemas from Pydantic models."""
        schemas = []

        for tool in self._tools.values():
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.input_model.model_json_schema(),
                    },
                }
            )

        return schemas

    def execute(self, name: str, arguments_json: str) -> dict:
        """
        Validate and execute one allowlisted tool.

        Returns JSON-compatible data for both success and expected failure.
        Never executes model-generated code or resolves dynamic function names.
        """
        tool = self._tools.get(name)

        if tool is None:
            return self._error(
                "UNKNOWN_TOOL",
                f"Tool '{name}' is not available.",
            )

        try:
            arguments = json.loads(arguments_json)

            if not isinstance(arguments, dict):
                return self._error(
                    "INVALID_ARGUMENTS",
                    "Tool arguments must be a JSON object.",
                )

            validated_args = tool.input_model.model_validate(arguments)
            result = tool.handler(validated_args)

            if isinstance(result, BaseModel):
                return {
                    "ok": True,
                    "data": result.model_dump(mode="json"),
                }

            return {
                "ok": True,
                "data": result,
            }

        except json.JSONDecodeError:
            return self._error(
                "INVALID_JSON",
                "Tool arguments are not valid JSON.",
            )

        except ValidationError as exc:
            # Keep validation details useful but do not expose input values.
            return {
                "ok": False,
                "error": {
                    "code": "ARGUMENT_VALIDATION_FAILED",
                    "message": "Tool arguments failed schema validation.",
                    "details": [
                        {
                            "field": ".".join(str(part) for part in error["loc"]),
                            "message": error["msg"],
                        }
                        for error in exc.errors()
                    ],
                },
            }

        except (
            financial.FinancialToolError,
            external_data.ExternalDataToolError,
        ) as exc:
            return self._error(exc.code, exc.message)

        except Exception as exc:
            logger.exception(
                "Unexpected underwriting tool failure: tool=%s error_type=%s",
                name,
                type(exc).__name__,
            )
            return self._error(
                "TOOL_EXECUTION_FAILED",
                "The requested tool could not be executed.",
            )

    @staticmethod
    def _error(code: str, message: str) -> dict:
        return {
            "ok": False,
            "error": {
                "code": code,
                "message": message,
            },
        }
