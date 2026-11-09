import json
import logging
import time
from datetime import datetime, timezone
from decimal import Decimal

from pydantic import ValidationError

from app.core.llm import LLMClient, LLMClientError, normalize_json_schema
from app.domain.models import (
    IntakeChannel,
    IntakeExtraction,
    IntakeResult,
    LoanApplication,
    ExtractionMetadata,
)
from app.prompts.intake import SYSTEM_PROMPT

logger = logging.getLogger(__name__)


class IntakeExtractionError(Exception):
    """Raised when intake extraction cannot produce valid structured data."""


class IncompleteApplicationError(Exception):
    """Raised when mandatory application information is unavailable."""

    def __init__(
        self,
        message: str,
        *,
        extraction: IntakeExtraction | None = None,
        metadata: ExtractionMetadata | None = None,
        missing_fields: list[str] | None = None,
    ):
        super().__init__(message)
        self.extraction = extraction
        self.metadata = metadata
        self.missing_fields = missing_fields or []


class IntakeAgent:
    def __init__(self, llm: LLMClient, max_attempts: int = 2):
        if max_attempts < 1 or max_attempts > 2:
            raise ValueError("max_attempts must be 1 or 2")

        self.llm = llm
        self.max_attempts = max_attempts

    @staticmethod
    def _provider_name(model: str) -> str:
        if model.startswith("gemini-") or model.startswith("gemini/"):
            return "gemini"

        if "/" in model:
            return model.split("/", 1)[0]

        return "unknown"

    def extract(
        self,
        application_text: str,
        application_id: str,
        applicant_id: str,
        channel: IntakeChannel,
    ) -> IntakeResult:

        if not application_text.strip():
            raise ValueError("Application text cannot be empty")

        started_at = time.perf_counter()
        errors = None

        for attempt in range(1, self.max_attempts + 1):
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": self._build_user_prompt(
                        application_text,
                        errors,
                    ),
                },
            ]

            try:
                response = self.llm.complete(
                    messages,
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": "wealthpilot_intake",
                            "strict": True,
                            "schema": normalize_json_schema(
                                IntakeExtraction.model_json_schema()
                            ),
                        },
                    },
                )

                extracted = IntakeExtraction.model_validate_json(response.content)
                metadata = ExtractionMetadata(
                    provider=self._provider_name(self.llm.config.model),
                    model=response.model,
                    attempts=attempt,
                    latency_ms=(time.perf_counter() - started_at) * 1000,
                    prompt_tokens=getattr(response, "prompt_tokens", None),
                    completion_tokens=getattr(response, "completion_tokens", None),
                    cost_usd=getattr(response, "cost_usd", None),
                )
                required_fields = (
                    "business_name",
                    "sector",
                    "requested_amount_inr",
                    "requested_tenor_months",
                    "purpose",
                )

                missing_fields = [
                    field
                    for field in required_fields
                    if getattr(extracted.loan_application, field) is None
                ]

                if missing_fields:
                    raise IncompleteApplicationError(
                        f"Missing mandatory application information: {missing_fields}",
                        extraction=extracted,
                        metadata=metadata,
                        missing_fields=missing_fields,
                    )
                loan_application = LoanApplication(
                    application_id=application_id,
                    applicant_id=applicant_id,
                    business_name=extracted.loan_application.business_name,
                    sector=extracted.loan_application.sector,
                    requested_amount_inr=(
                        extracted.loan_application.requested_amount_inr
                    ),
                    requested_tenor_months=(
                        extracted.loan_application.requested_tenor_months
                    ),
                    purpose=extracted.loan_application.purpose,
                    location=extracted.loan_application.location,
                    channel=channel,
                    received_at=datetime.now(timezone.utc),
                )

                return IntakeResult(
                    loan_application=loan_application,
                    financial_snapshot=extracted.financial_snapshot,
                    raw_narrative=application_text,
                    extraction_metadata=metadata,
                    validation_status=(
                        "incomplete"
                        if extracted.financial_snapshot.missing_fields
                        else "validated"
                    ),
                )

            except ValidationError as exc:
                errors = str(exc)
                logger.warning(
                    "Intake validation failed on attempt %s",
                    attempt,
                )

            except LLMClientError:
                # Provider failures are not schema failures.
                # Do not waste the repair attempt on an unavailable API.
                raise

        raise IntakeExtractionError(
            f"Could not produce valid intake extraction "
            f"after {self.max_attempts} attempts. "
            f"Last validation error: {errors}"
        )

    @staticmethod
    def _provider_name(model: str) -> str:
        return model.split("/", 1)[0] if "/" in model else "unknown"

    @staticmethod
    def _build_user_prompt(
        application_text: str,
        previous_errors: str | None,
    ) -> str:
        prompt = f"""
Extract the loan application details from the following untrusted narrative.

<application_narrative>
{application_text}
</application_narrative>
"""

        if previous_errors:
            prompt += f"""

Your previous response failed Pydantic validation.

Validation errors:
{previous_errors}

Correct the response. Do not invent missing facts.
"""

        return prompt
