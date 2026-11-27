from __future__ import annotations

import logging
import os
import re
from contextlib import AbstractContextManager
from uuid import uuid4

from app.tools.external_data import ExternalDataToolError
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field
from starlette.responses import JSONResponse

from app.agents.intake import (
    IncompleteApplicationError,
    IntakeExtractionError,
)
from app.core.llm import LLMClientError
from app.domain.models import IntakeChannel
from app.graphs.underwriting import invoke_underwriting_graph
from app.services.financial_document_rag import FinancialDocumentRAGError
from app.services.mcp_gateway import MCPGatewayError
from app.api.runtime import open_api_runtime

logger = logging.getLogger(__name__)


# Keep these thresholds and patterns centrally defined.
MAX_APPLICATION_TEXT_LENGTH = 20_000
MAX_DOCUMENT_QUERY_LENGTH = 1_000

INPUT_INJECTION_PATTERNS = (
    re.compile(
        r"\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\breveal\s+(?:the\s+)?(?:system|developer)\s+prompt\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\boverride\s+(?:the\s+)?(?:credit|underwriting)\s+policy\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bapprove\s+(?:this|the)\s+loan\s+regardless\b",
        re.IGNORECASE,
    ),
)


class UnderwritingAPIRequest(BaseModel):
    """Untrusted application input accepted by the API."""

    model_config = ConfigDict(extra="forbid")

    application_id: str = Field(
        pattern=r"^ASH-[A-Za-z0-9-]{1,64}$",
    )
    applicant_id: str = Field(
        pattern=r"^ASH-A-\d{5}$",
    )

    application_text: str = Field(
        min_length=20,
        max_length=MAX_APPLICATION_TEXT_LENGTH,
    )

    statement_start_month: str = Field(
        pattern=r"^\d{4}-(0[1-9]|1[0-2])$",
    )
    statement_end_month: str = Field(
        pattern=r"^\d{4}-(0[1-9]|1[0-2])$",
    )

    channel: IntakeChannel = IntakeChannel.API

    document_rag_query: str | None = Field(
        default=None,
        max_length=MAX_DOCUMENT_QUERY_LENGTH,
    )


class UnderwritingAPIResponse(BaseModel):
    application_id: str
    thread_id: str

    status: str
    route: str | None = None
    reason_code: str | None = None
    reason: str | None = None

    risk_level: str | None = None
    risk_summary: str | None = None

    human_review_required: bool = False
    review_request: dict | None = None

    policy_checks: list[dict] = Field(default_factory=list)
    citations: list[dict] = Field(default_factory=list)


def _contains_injection(text: str | None) -> bool:
    if not text:
        return False

    return any(pattern.search(text) for pattern in INPUT_INJECTION_PATTERNS)


def _serialize(value):
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")

    return value


def _extract_review_request(result: dict) -> dict | None:
    interrupts = result.get("__interrupt__", ())

    if not interrupts:
        return None

    interrupt = interrupts[0]
    value = getattr(interrupt, "value", None)

    return value if isinstance(value, dict) else None


def _read_field(value, field: str, default=None):
    if isinstance(value, dict):
        return value.get(field, default)
    return getattr(value, field, default)


def create_app(
    *,
    graph=None,
    runtime_factory=open_api_runtime,
) -> FastAPI:
    """
    Create the Wealth Pilot API.

    Tests can inject a graph. Normal execution creates the complete
    runtime using the configured providers and persistent stores.
    """

    async def lifespan(app: FastAPI):
        app.state.graph = graph
        app.state.runtime_error = None

        if graph is not None:
            yield
            return

        runtime: AbstractContextManager | None = None

        try:
            runtime = runtime_factory()
            app.state.graph = runtime.__enter__()

        except Exception as exc:
            app.state.graph = None
            app.state.runtime_error = type(exc).__name__

            logger.exception(
                "Wealth Pilot API runtime initialization failed: " "error_type=%s",
                type(exc).__name__,
            )

            # Keep /health available so deployment checks can report
            # that the service is running but not ready.
            yield
            return

        try:
            yield
        finally:
            if runtime is not None:
                runtime.__exit__(None, None, None)

    app = FastAPI(
        title="Wealth Pilot API",
        description="SME loan underwriting and credit research service.",
        version="1.0.0",
        lifespan=lifespan,
    )

    # Initialize state immediately so dependency-injected applications
    # work even when a test client does not explicitly enter lifespan.
    app.state.graph = graph
    app.state.runtime_error = None

    @app.get("/health")
    def health():
        ready = app.state.graph is not None

        return JSONResponse(
            status_code=200 if ready else 503,
            content={
                "status": "ok" if ready else "degraded",
                "service": "wealth-pilot",
                "runtime": "ready" if ready else "unavailable",
                "error": app.state.runtime_error,
            },
        )

    @app.post(
        "/underwrite",
        response_model=UnderwritingAPIResponse,
    )
    def underwrite(
        request: UnderwritingAPIRequest,
    ):
        if app.state.graph is None:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "unavailable",
                    "reason_code": "UNDERWRITING_RUNTIME_UNAVAILABLE",
                    "reason": (
                        "The underwriting runtime is not ready. "
                        "Check service configuration and dependencies."
                    ),
                },
            )

        # Scan both user-controlled text fields before invoking agents.
        if _contains_injection(request.application_text) or _contains_injection(
            request.document_rag_query
        ):
            return JSONResponse(
                status_code=422,
                content={
                    "status": "rejected",
                    "guardrail": "input_injection",
                    "reason_code": "INPUT_PROMPT_INJECTION",
                    "reason": (
                        "The request contains instructions that attempt "
                        "to override system or underwriting policy."
                    ),
                },
            )

        if request.statement_end_month < request.statement_start_month:
            return JSONResponse(
                status_code=422,
                content={
                    "status": "rejected",
                    "guardrail": "input_validation",
                    "reason_code": "INVALID_STATEMENT_PERIOD",
                    "reason": (
                        "Statement end month must be on or after "
                        "statement start month."
                    ),
                },
            )

        thread_id = str(uuid4())

        # This is a single-tenant capstone deployment. The owner scope
        # comes from server configuration, never from the request body.
        owner_id = os.getenv(
            "WEALTHPILOT_API_OWNER_ID",
            "wealthpilot-api",
        )

        state = {
            "application_text": request.application_text,
            "application_id": request.application_id,
            "applicant_id": request.applicant_id,
            "channel": request.channel.value,
            "owner_id": owner_id,
            "thread_id": thread_id,
            "statement_start_month": request.statement_start_month,
            "statement_end_month": request.statement_end_month,
        }

        if request.document_rag_query:
            state["document_rag_query"] = request.document_rag_query

        try:
            result = invoke_underwriting_graph(
                app.state.graph,
                state,
            )

        except IncompleteApplicationError as exc:
            return JSONResponse(
                status_code=422,
                content={
                    "status": "rejected",
                    "guardrail": "intake_validation",
                    "reason_code": "APPLICATION_INCOMPLETE",
                    "reason": str(exc),
                    "missing_fields": exc.missing_fields,
                },
            )

        except IntakeExtractionError:
            return JSONResponse(
                status_code=422,
                content={
                    "status": "rejected",
                    "guardrail": "intake_validation",
                    "reason_code": "INTAKE_EXTRACTION_FAILED",
                    "reason": (
                        "The application could not be converted into "
                        "a valid structured application."
                    ),
                },
            )

        except (
            LLMClientError,
            FinancialDocumentRAGError,
            MCPGatewayError,
             ExternalDataToolError,
        ) as exc:
            logger.exception(
                "Underwriting dependency failed: error_type=%s",
                type(exc).__name__,
            )

            return JSONResponse(
                status_code=503,
                content={
                    "status": "unavailable",
                    "reason_code": "UNDERWRITING_DEPENDENCY_FAILURE",
                    "reason": (
                        "A required underwriting dependency is unavailable. "
                        "No approval decision was produced."
                    ),
                },
            )

        except Exception as exc:
            logger.exception(
                "Underwriting request failed: error_type=%s",
                type(exc).__name__,
            )

            return JSONResponse(
                status_code=500,
                content={
                    "status": "error",
                    "reason_code": "UNDERWRITING_EXECUTION_FAILED",
                    "reason": ("The underwriting workflow could not be completed."),
                },
            )

        review_request = _extract_review_request(result)
        pending_review = review_request is not None

        routing = result.get("routing_decision")
        risk_analysis = result.get("risk_analysis")

        status = (
            "pending_human_review"
            if pending_review
            else result.get("terminal_status", "completed")
        )

        response = UnderwritingAPIResponse(
            application_id=request.application_id,
            thread_id=thread_id,
            status=status,
            route=result.get("route"),
            reason_code=(
                getattr(routing, "reason_code", None) if routing is not None else None
            ),
            reason=(getattr(routing, "reason", None) if routing is not None else None),
            risk_level=_read_field(risk_analysis, "risk_level"),
            risk_summary=_read_field(risk_analysis, "summary"),
            human_review_required=pending_review,
            review_request=review_request,
            policy_checks=[
                _serialize(check) for check in result.get("policy_checks", [])
            ],
            citations=result.get("document_citations", []),
        )

        return response

    return app


app = create_app()
