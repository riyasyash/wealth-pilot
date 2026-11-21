from decimal import Decimal, InvalidOperation
import json
import logging
import re

from app.core.llm import LLMClient, LLMClientError
from app.domain.committee_models import (
    CommitteeCritique,
    CommitteeIssue,
    ComplianceReview,
    RiskReview,
)
from app.domain.underwriting_models import EvidenceItem, RiskAnalysis
from app.prompts.committee_critic import SYSTEM_PROMPT

logger = logging.getLogger(__name__)


class CommitteeCriticError(Exception):
    """Raised when independent committee criticism cannot complete safely."""


class CommitteeCriticAgent:
    """
    Independently challenge the consolidated underwriting assessment.

    The critic has no tools and cannot make lending decisions.
    Evidence references are checked against an application-validated
    manifest before the critic's verdict is accepted.
    """

    def __init__(
        self,
        llm: LLMClient,
        *,
        committee_prompt: str | None = None,
    ):
        if committee_prompt is not None:
            if not isinstance(committee_prompt, str) or not committee_prompt.strip():
                raise ValueError("committee_prompt must be a non-empty string")
        self.llm = llm
        self.system_prompt = (
            f"{SYSTEM_PROMPT.strip()}\n\n"
            "ADDITIONAL MCP COMMITTEE GUIDANCE\n"
            f"{committee_prompt.strip()}"
            if committee_prompt is not None
            else SYSTEM_PROMPT
        )

    def review(
        self,
        *,
        analyst_assessment: RiskAnalysis,
        risk_review: RiskReview,
        compliance_review: ComplianceReview,
        validated_evidence: list[EvidenceItem],
    ) -> CommitteeCritique:
        """
        Critique the underwriting assessment and independent reviews.

        validated_evidence must originate from application-validated
        successful tool executions, not from model-generated output.
        """

        if not isinstance(analyst_assessment, RiskAnalysis):
            raise TypeError("analyst_assessment must be validated")

        if not isinstance(risk_review, RiskReview):
            raise TypeError("risk_review must be validated")

        if not isinstance(compliance_review, ComplianceReview):
            raise TypeError("compliance_review must be validated")

        if not isinstance(validated_evidence, list) or any(
            not isinstance(item, EvidenceItem) for item in validated_evidence
        ):
            raise TypeError("validated_evidence must be a list of EvidenceItem")

        context = self._build_critic_context(
            analyst_assessment=analyst_assessment,
            risk_review=risk_review,
            compliance_review=compliance_review,
            validated_evidence=validated_evidence,
        )

        messages = [
            {
                "role": "system",
                "content": self.system_prompt,
            },
            {
                "role": "user",
                "content": (
                    "Independently critique the following underwriting "
                    "committee assessment. Compare all evidence references "
                    "and numerical claims against the validated evidence "
                    "manifest. Identify unresolved issues and return the "
                    "appropriate committee verdict.\n\n"
                    "<committee_context>\n"
                    f"{json.dumps(context, ensure_ascii=False, indent=2)}\n"
                    "</committee_context>"
                ),
            },
        ]

        try:
            response = self.llm.complete(
                messages,
                response_format=_committee_critique_response_format(),
            )

        except LLMClientError:
            raise

        except Exception as exc:
            logger.exception(
                "Committee critic LLM call failed: error_type=%s",
                type(exc).__name__,
            )
            raise CommitteeCriticError("Committee critic LLM call failed") from exc

        if not isinstance(response.content, str) or not response.content.strip():
            raise CommitteeCriticError("Committee critic returned an empty response")

        try:
            critique = CommitteeCritique.model_validate_json(response.content)

        except Exception as exc:
            logger.warning(
                "Committee critic response validation failed: error_type=%s",
                type(exc).__name__,
            )
            raise CommitteeCriticError(
                "Committee critic returned an invalid CommitteeCritique: "
                f"{type(exc).__name__}"
            ) from exc

        return self._enforce_evidence_integrity(
            critique=critique,
            analyst_assessment=analyst_assessment,
            risk_review=risk_review,
            compliance_review=compliance_review,
            validated_evidence=validated_evidence,
        )

    @staticmethod
    def _evidence_key(item: EvidenceItem) -> tuple:
        return (
            item.tool_name,
            item.tool_call_id,
            item.source,
            item.finding,
        )

    @classmethod
    def _build_critic_context(
        cls,
        *,
        analyst_assessment: RiskAnalysis,
        risk_review: RiskReview,
        compliance_review: ComplianceReview,
        validated_evidence: list[EvidenceItem],
    ) -> dict:
        """
        Build an allowlisted, identity-free committee context.

        The context contains no raw applicant identity or application data.
        """

        return {
            "analyst_assessment": analyst_assessment.model_dump(mode="json"),
            "risk_review": risk_review.model_dump(mode="json"),
            "compliance_review": compliance_review.model_dump(mode="json"),
            "validated_evidence_manifest": [
                item.model_dump(mode="json") for item in validated_evidence
            ],
        }

    @classmethod
    def _find_invalid_evidence(
        cls,
        *,
        analyst_assessment: RiskAnalysis,
        risk_review: RiskReview,
        validated_evidence: list[EvidenceItem],
    ) -> list[CommitteeIssue]:
        """
        Identify references not present in the application-validated manifest.

        This check is deterministic; it does not depend on LLM judgement.
        """

        allowed = {cls._evidence_key(item) for item in validated_evidence}

        issues = []

        sources = (
            ("analyst", analyst_assessment.evidence),
            ("risk_reviewer", risk_review.evidence),
        )

        for source_name, evidence_items in sources:
            for item in evidence_items:
                if cls._evidence_key(item) in allowed:
                    continue

                issues.append(
                    CommitteeIssue(
                        category="fabricated_citation",
                        description=(
                            f"The {source_name} supplied an evidence "
                            "reference that does not exactly match the "
                            "application-validated evidence manifest."
                        ),
                        affected_claim=(
                            f"{item.tool_name}:{item.tool_call_id}:" f"{item.source}"
                        ),
                        expected_correction=(
                            "Remove the unsupported reference or replace it "
                            "with the exact validated evidence finding."
                        ),
                    )
                )

        return issues

    @classmethod
    def _enforce_evidence_integrity(
        cls,
        *,
        critique: CommitteeCritique,
        analyst_assessment: RiskAnalysis,
        risk_review: RiskReview,
        compliance_review: ComplianceReview,
        validated_evidence: list[EvidenceItem],
    ) -> CommitteeCritique:
        """Apply deterministic evidence and compliance guardrails."""

        deterministic_issues = cls._find_invalid_evidence(
            analyst_assessment=analyst_assessment,
            risk_review=risk_review,
            validated_evidence=validated_evidence,
        )
        deterministic_issues.extend(
            cls._find_incorrect_bureau_scores(
                analyst_assessment=analyst_assessment,
                risk_review=risk_review,
                validated_evidence=validated_evidence,
            )
        )

        compliance_requires_escalation = (
            compliance_review.status != "pass"
            or bool(compliance_review.policy_concerns)
            or bool(compliance_review.fair_lending_concerns)
        )

        risk_requires_escalation = risk_review.status == "unable_to_assess"
        risk_requires_revision = risk_review.status == "concern"

        if compliance_requires_escalation:
            deterministic_issues.append(
                CommitteeIssue(
                    category="compliance_concern",
                    description=(
                        "The Compliance Reviewer identified unresolved "
                        "compliance or fair-lending concerns."
                    ),
                    affected_claim=None,
                    expected_correction=(
                        "Resolve the compliance concerns through the "
                        "appropriate review process before proceeding."
                    ),
                )
            )

        if risk_requires_escalation:
            deterministic_issues.append(
                CommitteeIssue(
                    category="missing_evidence",
                    description=(
                        "The Risk Reviewer could not complete an "
                        "independent assessment."
                    ),
                    expected_correction=(
                        "Resolve the evidence gaps or escalate for human review."
                    ),
                )
            )
        if risk_requires_revision:
            deterministic_issues.append(
                CommitteeIssue(
                    category="risk_inconsistency",
                    description=(
                        "The Risk Reviewer identified unresolved risk concerns."
                    ),
                    expected_correction=(
                        "Address the challenged findings and obtain a satisfactory "
                        "independent risk review before proceeding."
                    ),
                )
            )

        if not deterministic_issues:
            return critique

        merged_issues = list(critique.issues)

        existing = {
            (
                issue.category,
                issue.affected_claim,
                issue.description,
            )
            for issue in merged_issues
        }

        for issue in deterministic_issues:
            key = (
                issue.category,
                issue.affected_claim,
                issue.description,
            )

            if key not in existing:
                merged_issues.append(issue)
                existing.add(key)

        if compliance_requires_escalation or risk_requires_escalation:
            verdict = "escalate"
        elif critique.verdict == "escalate":
            verdict = "escalate"
        else:
            verdict = "revise_analyst"

        return critique.model_copy(
            update={
                "verdict": verdict,
                "issues": merged_issues,
                "reasoning": (
                    critique.reasoning + " Application-level validation identified "
                    "conditions requiring revision or escalation."
                ),
            }
        )

    @staticmethod
    def _canonical_bureau_score(
        validated_evidence: list[EvidenceItem],
    ) -> Decimal | None:
        """Read the authoritative bureau score from validated tool evidence."""

        for item in validated_evidence:
            if item.source.rsplit(".", 1)[-1] != "bureau_score":
                continue

            _, separator, raw_value = item.finding.partition("=")

            if not separator:
                continue

            try:
                value = json.loads(raw_value.strip())
                score = Decimal(str(value))
            except (json.JSONDecodeError, InvalidOperation, ValueError):
                continue

            if score.is_finite():
                return score

        return None

    @classmethod
    def _find_incorrect_bureau_scores(
        cls,
        *,
        analyst_assessment: RiskAnalysis,
        risk_review: RiskReview,
        validated_evidence: list[EvidenceItem],
    ) -> list[CommitteeIssue]:
        """Compare explicitly labelled bureau-score claims with tool evidence."""

        canonical_score = cls._canonical_bureau_score(validated_evidence)

        if canonical_score is None:
            return []

        score_pattern = re.compile(
            r"\bbureau\s+score" r"(?:\s+of)?\s*[:=]?\s*([\d,]+)\b",
            re.IGNORECASE,
        )

        claims = [
            ("analyst", analyst_assessment.summary),
            *[
                ("analyst", claim)
                for claim in (
                    analyst_assessment.key_risks
                    + analyst_assessment.mitigants
                    + analyst_assessment.missing_information
                    + analyst_assessment.limitations
                )
            ],
            ("risk_reviewer", risk_review.assessment),
            *[
                ("risk_reviewer", claim)
                for claim in (
                    risk_review.challenged_findings
                    + risk_review.additional_risks
                    + risk_review.unsupported_claims
                )
            ],
        ]

        issues = []

        for source_name, text in claims:
            for match in score_pattern.finditer(text):
                raw_claim = match.group(1).replace(",", "")

                try:
                    claimed_score = Decimal(raw_claim)
                except InvalidOperation:
                    continue

                if claimed_score == canonical_score:
                    continue

                issues.append(
                    CommitteeIssue(
                        category="incorrect_figure",
                        description=(
                            f"The {source_name} stated a bureau score of "
                            f"{claimed_score}, but validated tool evidence "
                            f"reports {canonical_score}."
                        ),
                        affected_claim=(f"bureau score = {claimed_score}"),
                        expected_correction=(
                            f"Use the validated bureau score " f"{canonical_score}."
                        ),
                    )
                )

        return issues


def _committee_critique_response_format() -> dict:
    schema = CommitteeCritique.model_json_schema()

    return {
        "type": "json_schema",
        "json_schema": {
            "name": "committee_critique",
            "description": (
                "Independent underwriting committee critique. "
                "Not a lending decision."
            ),
            "strict": True,
            "schema": schema,
        },
    }
