import json
import logging

from app.core.llm import LLMClient, LLMClientError
from app.domain.committee_models import ComplianceReview
from app.domain.rag_models import (
    DocumentCitation,
    FinancialDocumentAnswer,
)
from app.domain.underwriting_models import RiskAnalysis
from app.prompts.compliance_reviewer import (
    SYSTEM_PROMPT as COMPLIANCE_REVIEWER_SYSTEM_PROMPT,
)

logger = logging.getLogger(__name__)


class ComplianceReviewerError(Exception):
    """Raised when independent compliance review cannot complete safely."""


class ComplianceReviewerAgent:
    """Independently assess fair-lending and policy compliance."""

    def __init__(
        self,
        llm: LLMClient,
        *,
        fair_lending_policy: str,
    ):
        if not isinstance(fair_lending_policy, str):
            raise TypeError("fair_lending_policy must be a string")

        if not fair_lending_policy.strip():
            raise ValueError("fair_lending_policy cannot be empty")

        self.llm = llm
        self.fair_lending_policy = fair_lending_policy.strip()

    def review(
        self,
        *,
        risk_analysis: RiskAnalysis,
        retrieved_policy_context: FinancialDocumentAnswer | None = None,
    ) -> ComplianceReview:
        """
        Review the underwriting rationale against authoritative policy.

        The reviewer has no tools and cannot modify deterministic
        policy findings or make a lending decision.
        """

        if not isinstance(risk_analysis, RiskAnalysis):
            raise TypeError("risk_analysis must be validated")

        if retrieved_policy_context is not None and not isinstance(
            retrieved_policy_context,
            FinancialDocumentAnswer,
        ):
            raise TypeError("retrieved_policy_context must be validated")

        compliance_context = self._build_compliance_context(
            risk_analysis=risk_analysis,
            retrieved_policy_context=retrieved_policy_context,
        )

        messages = [
            {
                "role": "system",
                "content": COMPLIANCE_REVIEWER_SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": compliance_context,
            },
        ]

        try:
            response = self.llm.complete(
                messages,
                response_format=_compliance_review_response_format(),
            )

        except LLMClientError:
            raise

        except Exception as exc:
            logger.exception(
                "Compliance reviewer LLM call failed: error_type=%s",
                type(exc).__name__,
            )
            raise ComplianceReviewerError(
                "Compliance reviewer LLM call failed"
            ) from exc

        if not isinstance(response.content, str) or not response.content.strip():
            raise ComplianceReviewerError(
                "Compliance reviewer returned an empty response"
            )

        try:
            review = ComplianceReview.model_validate_json(response.content)

        except Exception as exc:
            logger.warning(
                "Compliance reviewer response validation failed: " "error_type=%s",
                type(exc).__name__,
            )
            raise ComplianceReviewerError(
                "Compliance reviewer returned an invalid ComplianceReview: "
                f"{type(exc).__name__}"
            ) from exc

        return self._canonicalize_document_citations(
            review=review,
            retrieved_policy_context=retrieved_policy_context,
        )


    def _build_compliance_context(
        self,
        *,
        risk_analysis: RiskAnalysis,
        retrieved_policy_context: FinancialDocumentAnswer | None,
    ) -> str:
        """
        Build a scoped compliance context.

        Unlike the Risk Reviewer, the Compliance Reviewer receives
        the analyst's narrative because it must audit that narrative
        for prohibited attributes and proxies.

        Raw applicant identity and application fields are excluded.
        """

        analyst_assessment = {
            "risk_level": risk_analysis.risk_level,
            "summary": risk_analysis.summary,
            "key_risks": risk_analysis.key_risks,
            "mitigants": risk_analysis.mitigants,
            "missing_information": risk_analysis.missing_information,
            "limitations": risk_analysis.limitations,
            "policy_checks": [
                check.model_dump(mode="json") for check in risk_analysis.policy_checks
            ],
            "evidence_sufficiency": (
                risk_analysis.evidence_sufficiency.model_dump(mode="json")
                if risk_analysis.evidence_sufficiency is not None
                else None
            ),
            "evidence": [
                item.model_dump(mode="json") for item in risk_analysis.evidence
            ],
        }

        retrieved_policy = None

        if retrieved_policy_context is not None:
            retrieved_policy = retrieved_policy_context.model_dump(mode="json")

        return json.dumps(
            {
                "fair_lending_policy": self.fair_lending_policy,
                "analyst_assessment": analyst_assessment,
                "retrieved_policy_context": retrieved_policy,
            },
            indent=2,
            default=str,
        )

    @classmethod
    def _canonicalize_document_citations(
        cls,
        *,
        review: ComplianceReview,
        retrieved_policy_context: FinancialDocumentAnswer | None,
    ) -> ComplianceReview:
        manifest = (
            retrieved_policy_context.citations
            if retrieved_policy_context is not None
            else []
        )

        canonical_by_chunk_id: dict[str, DocumentCitation] = {}

        for citation in manifest:
            if citation.chunk_id in canonical_by_chunk_id:
                raise ComplianceReviewerError(
                    "Retrieved-policy citation manifest contains duplicate chunk IDs"
                )

            canonical_by_chunk_id[citation.chunk_id] = citation

        canonical_citations: list[DocumentCitation] = []

        for citation in review.document_citations:
            canonical = canonical_by_chunk_id.get(citation.chunk_id)

            if canonical is None:
                raise ComplianceReviewerError(
                    "Document citation references an unknown retrieved-policy chunk"
                )

            canonical_citations.append(canonical)

        return review.model_copy(update={"document_citations": canonical_citations})


def _compliance_review_response_format() -> dict:
    schema = ComplianceReview.model_json_schema()

    return {
        "type": "json_schema",
        "json_schema": {
            "name": "compliance_review",
            "description": (
                "Independent SME lending compliance and fair-lending "
                "review. Not a lending decision."
            ),
            "strict": True,
            "schema": schema,
        },
    }
