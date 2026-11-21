from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from pydantic import Field, ValidationError

from app.domain.external_data_models import (
    BankStatementLookupInput,
    CreditBureauLookupInput,
)
from app.tools.external_data import (
    ExternalDataToolError,
    get_bank_statement_analysis as lookup_bank_statements,
)

from app.services.credit_bureau import credit_bureau_service

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FAIR_LENDING_POLICY_PATH = (
    PROJECT_ROOT / "data" / "wealthpilot" / "corpus" / "markdown" / "fair-lending.md"
)

mcp = MCPServer("wealthpilot-financial-systems")


def _success(data: dict) -> dict[str, object]:
    return {
        "ok": True,
        "data": data,
    }


def _failure(code: str, message: str) -> dict[str, object]:
    return {
        "ok": False,
        "error": {
            "code": code,
            "message": message,
        },
    }


@mcp.tool()
def get_credit_bureau_report(
    applicant_id: Annotated[
        str,
        Field(
            pattern=r"^ASH-A-\d{5}$",
            description="Registered WealthPilot applicant identifier.",
        ),
    ],
) -> dict:
    """
    Retrieve the mock credit-bureau report for an SME loan applicant.

    Use when:
        The underwriting workflow needs verified mock bureau attributes.

    Do not use when:
        The applicant identifier is unavailable or invalid.

    Returns:
        Bureau score, repayment history, enquiries, trade lines,
        write-off amount and report date.

    Important:
        This tool retrieves evidence only. It never approves or
        rejects a loan.
    """
    try:
        request = CreditBureauLookupInput(
            applicant_id=applicant_id,
        )

        result = credit_bureau_service.get_report(request)

        return _success(result.model_dump(mode="json"))

    except ExternalDataToolError as exc:
        return _failure(exc.code, exc.message)
    except ValidationError as exc:
        logger.warning(
            "MCP input validation failed: error_count=%s",
            len(exc.errors()),
        )
        return _failure(
            "INVALID_ARGUMENTS",
            "The supplied arguments failed validation.",
        )

    except Exception as exc:
        logger.exception(
            "MCP bureau lookup failed: error_type=%s",
            type(exc).__name__,
        )
        return _failure(
            "BUREAU_LOOKUP_FAILED",
            "The credit-bureau lookup could not be completed.",
        )


@mcp.tool()
def get_bank_statement_analysis(
    applicant_id: Annotated[
        str,
        Field(
            pattern=r"^ASH-A-\d{5}$",
            description="Registered WealthPilot applicant identifier.",
        ),
    ],
    start_month: Annotated[
        str,
        Field(
            pattern=r"^\d{4}-(0[1-9]|1[0-2])$",
            description="Inclusive first month, YYYY-MM.",
        ),
    ],
    end_month: Annotated[
        str,
        Field(
            pattern=r"^\d{4}-(0[1-9]|1[0-2])$",
            description="Inclusive last month, YYYY-MM.",
        ),
    ],
) -> dict:
    """
    Retrieve SME bank statements and calculate actual coverage.

    Use when:
        Assessing operating cash flow and reviewing financial evidence.

    Do not use when:
        The applicant identifier or statement period is unknown.

    Returns:
        Statement records, monthly coverage, missing months,
        duplicate months and data-quality warnings.

    Important:
        Missing statements must never be fabricated.
        Bank inflows must not be treated as verified revenue.
    """
    try:
        request = BankStatementLookupInput(
            applicant_id=applicant_id,
            start_month=start_month,
            end_month=end_month,
        )

        result = lookup_bank_statements(request)

        return _success(result.model_dump(mode="json"))

    except ExternalDataToolError as exc:
        return _failure(exc.code, exc.message)
    except ValidationError as exc:
        logger.warning(
            "MCP input validation failed: error_count=%s",
            len(exc.errors()),
        )
        return _failure(
            "INVALID_ARGUMENTS",
            "The supplied arguments failed validation.",
        )

    except Exception as exc:
        logger.exception(
            "MCP bank statement lookup failed: error_type=%s",
            type(exc).__name__,
        )
        return _failure(
            "BANK_STATEMENT_LOOKUP_FAILED",
            "The bank statement lookup could not be completed.",
        )


@mcp.resource("wealthpilot://policies/fair-lending")
def fair_lending_policy() -> str:
    """
    Read the authoritative Fair Lending and Non-Discrimination Standard.

    This is read-only policy context for the underwriting committee.
    """
    try:
        return FAIR_LENDING_POLICY_PATH.read_text(encoding="utf-8")

    except OSError as exc:
        logger.exception(
            "Fair lending policy resource unavailable: error_type=%s",
            type(exc).__name__,
        )
        raise RuntimeError("Fair lending policy resource is unavailable.") from exc


@mcp.prompt()
def committee_review_prompt() -> str:
    """
    Provide the standard review instructions for the underwriting committee.

    Use this prompt when reviewing an SME loan recommendation.
    """
    return """
    You are participating in the WealthPilot SME Underwriting Committee.

    Assess only the financial evidence and policy material provided.

    Analyst:
        Produce an evidence-backed underwriting recommendation.

    Risk Reviewer:
        Challenge financial calculations, assumptions and risk signals.

    Compliance Reviewer:
        Check fair lending, policy compliance and approval authority.

    All findings must reference available evidence.

    Never use protected attributes or demographic proxies to influence
    creditworthiness or underwriting outcomes.

    Never fabricate policy citations or financial figures.

    Deterministic policy checks and human approval requirements
    cannot be overridden by an LLM.
    """


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    # Never print to stdout: stdio is the MCP JSON-RPC transport.
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
