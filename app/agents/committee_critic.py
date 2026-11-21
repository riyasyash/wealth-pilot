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

    @staticmethod
    def _normalized_tokens(value: str) -> set[str]:
        """Normalize words for conservative, identity-free claim matching."""
        tokens = re.findall(r"[a-z]+", value.lower().replace("_", " "))

        normalized = set()
        for token in tokens:
            if len(token) <= 2:
                continue

            if token.endswith("ies") and len(token) > 4:
                token = token[:-3] + "y"
            elif token.endswith("s") and not token.endswith("ss"):
                token = token[:-1]

            normalized.add(token)

        return normalized

    @classmethod
    def _is_already_addressed_omission(
        cls,
        *,
        issue: CommitteeIssue,
        analyst_assessment: RiskAnalysis,
    ) -> bool:
        """Reject omission allegations contradicted by explicit Analyst findings."""
        if issue.category not in {
            "risk_inconsistency",
            "unsupported_claim",
            "missing_evidence",
        }:
            return False

        claim_text = " ".join(
            part for part in (issue.description, issue.affected_claim or "") if part
        )

        omission_pattern = re.compile(
            r"\b(?:omitted|not mentioned|not considered|has not considered|"
            r"did not consider|failed to address|has not addressed|"
            r"not addressed|has not assessed|did not assess|"
            r"failed to assess|not assessed)\b",
            re.IGNORECASE,
        )

        if not omission_pattern.search(claim_text):
            return False

        analyst_text = " ".join(
            [
                analyst_assessment.summary,
                *analyst_assessment.key_risks,
                *analyst_assessment.mitigants,
                *analyst_assessment.missing_information,
                *analyst_assessment.limitations,
            ]
        )

        def normalize(text: str) -> str:
            text = text.lower().replace("_", " ")
            text = re.sub(r"[^a-z0-9\s]", " ", text)
            return re.sub(r"\s+", " ", text).strip()

        normalized_claim = normalize(claim_text)
        normalized_analyst = normalize(analyst_text)

        # Each subject has explicit evidence requirements. Merely mentioning
        # a subject is insufficient when the issue concerns an unassessed detail.
        subjects = {
            "bounced_instruments": {
                "claim_phrases": (
                    "bounced instrument",
                    "bounced instruments",
                    "instrument bounce",
                    "instrument bounces",
                ),
                "analyst_groups": (("bounced instrument", "instrument bounce"),),
                "requires_unassessed_status": False,
            },
            "export_receivables": {
                "claim_phrases": (
                    "export receivable",
                    "export receivables",
                ),
                "analyst_groups": (
                    ("export receivable",),
                    ("collectability",),
                    ("hedging",),
                ),
                "requires_unassessed_status": True,
            },
        }

        for subject in subjects.values():
            if not any(
                phrase in normalized_claim for phrase in subject["claim_phrases"]
            ):
                continue

            details_are_present = all(
                any(phrase in normalized_analyst for phrase in required_group)
                for required_group in subject["analyst_groups"]
            )

            if not details_are_present:
                return False

            if subject["requires_unassessed_status"]:
                status_phrases = (
                    "unassessed",
                    "not assessed",
                    "not been assessed",
                    "assessment unavailable",
                    "status unknown",
                )
                if not any(phrase in normalized_analyst for phrase in status_phrases):
                    return False

            return True

        return False

    @classmethod
    def _challenges_unable_to_assess(
        cls,
        issue: CommitteeIssue,
        analyst_assessment: RiskAnalysis,
    ) -> bool:
        """Identify a Critic issue that disputes the Analyst's inability to assess."""
        if issue.category not in {"unsupported_claim", "risk_inconsistency"}:
            return False

        claim_text = " ".join(
            part for part in (issue.description, issue.affected_claim or "") if part
        ).lower()

        return bool(
            re.search(
                r"unable[_ ]to[_ ]assess|unable to assess",
                claim_text,
            )
        ) or (
            analyst_assessment.risk_level == "unable_to_assess"
            and bool(
                re.search(
                    r"not justified|unjustified|not warranted|"
                    r"cannot be justified|should not be unable",
                    claim_text,
                )
            )
        )

    @classmethod
    def _adjudicate_reviewer_consistency(
        cls,
        *,
        critique: CommitteeCritique,
        analyst_assessment: RiskAnalysis,
    ) -> CommitteeCritique:
        """
        Remove reviewer challenges contradicted by explicit Analyst content
        or by application-generated evidence sufficiency.
        """
        evidence_sufficiency = analyst_assessment.evidence_sufficiency

        evidence_is_limited = (
            evidence_sufficiency is not None
            and evidence_sufficiency.status in {"limited", "insufficient"}
        )

        has_not_assessable_policy = any(
            check.status == "not_assessable"
            for check in analyst_assessment.policy_checks
        )

        filtered_issues = []

        for issue in critique.issues:
            if cls._is_already_addressed_omission(
                issue=issue,
                analyst_assessment=analyst_assessment,
            ):
                continue

            if (
                evidence_is_limited or has_not_assessable_policy
            ) and cls._challenges_unable_to_assess(
                issue,
                analyst_assessment,
            ):
                continue
            if cls._is_unsupported_risk_classification_challenge(
                issue,
                analyst_assessment,
            ):
                continue

            filtered_issues.append(issue)

        if len(filtered_issues) == len(critique.issues):
            return critique

        verdict = critique.verdict

        # A revision verdict based exclusively on rejected issues is no
        # longer justified. Preserve escalation because it may have other
        # grounds not represented by the filtered issue.
        if verdict == "revise_analyst" and not filtered_issues:
            verdict = "accept"

        return critique.model_copy(
            update={
                "verdict": verdict,
                "issues": filtered_issues,
                "reasoning": (
                    critique.reasoning
                    + " Application-level consistency checks removed "
                    "reviewer challenges contradicted by the Analyst's "
                    "explicit findings or by evidence-sufficiency metadata."
                ),
            }
        )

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
        """Apply deterministic evidence, risk and compliance guardrails."""
        critique = cls._adjudicate_reviewer_consistency(
            critique=critique,
            analyst_assessment=analyst_assessment,
        )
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

        compliance_requires_escalation = compliance_review.status != "pass" or bool(
            compliance_review.fair_lending_concerns
        )
        risk_requires_escalation = risk_review.status == "unable_to_assess"

        if compliance_review.fair_lending_concerns:
            deterministic_issues.append(
                CommitteeIssue(
                    category="compliance_concern",
                    description=(
                        "The Compliance Reviewer identified unresolved "
                        "fair-lending concerns."
                    ),
                    affected_claim=None,
                    expected_correction=(
                        "Resolve the fair-lending concerns through the "
                        "appropriate review process before proceeding."
                    ),
                )
            )

        elif compliance_review.status == "concern":
            if compliance_review.policy_concerns:
                deterministic_issues.append(
                    CommitteeIssue(
                        category="policy_conflict",
                        description=(
                            "The Compliance Reviewer identified underwriting "
                            "policy concerns. These must be reconciled against "
                            "the authoritative deterministic policy checks; "
                            "they are not automatically fair-lending violations."
                        ),
                        affected_claim=None,
                        expected_correction=(
                            "Compare the reported policy concerns with the "
                            "deterministic policy findings without changing "
                            "their statuses or thresholds."
                        ),
                    )
                )
            else:
                deterministic_issues.append(
                    CommitteeIssue(
                        category="compliance_concern",
                        description=(
                            "The Compliance Reviewer identified unresolved "
                            "compliance concerns."
                        ),
                        affected_claim=None,
                        expected_correction=(
                            "Resolve the compliance concerns through the "
                            "appropriate review process before proceeding."
                        ),
                    )
                )

        elif compliance_review.status == "unable_to_assess":
            deterministic_issues.append(
                CommitteeIssue(
                    category="missing_evidence",
                    description=(
                        "The Compliance Reviewer could not complete an "
                        "independent compliance assessment with the "
                        "available evidence."
                    ),
                    affected_claim=None,
                    expected_correction=(
                        "Resolve the evidence gaps or escalate for "
                        "human review. Do not classify uncertainty as "
                        "a confirmed compliance violation."
                    ),
                )
            )

        if risk_requires_escalation:
            deterministic_issues.append(
                CommitteeIssue(
                    category="missing_evidence",
                    description=(
                        "The Risk Reviewer could not complete an "
                        "independent risk assessment."
                    ),
                    expected_correction=(
                        "Resolve the evidence gaps or escalate for human review."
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
        elif deterministic_issues:
            verdict = "revise_analyst"
        else:
            verdict = critique.verdict

        return critique.model_copy(
            update={
                "verdict": verdict,
                "issues": merged_issues,
                "reasoning": (
                    critique.reasoning + " Application-level validation identified "
                    "conditions requiring review."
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

    @staticmethod
    def _is_unsupported_risk_classification_challenge(
        issue: CommitteeIssue,
        analyst_assessment: RiskAnalysis,
    ) -> bool:
        """Reject challenges that confuse policy failure with assessability."""
        if analyst_assessment.risk_level != "unable_to_assess":
            return False

        sufficiency = analyst_assessment.evidence_sufficiency

        if sufficiency is None or sufficiency.status not in {
            "limited",
            "insufficient",
        }:
            return False

        if issue.category not in {
            "unsupported_claim",
            "risk_inconsistency",
            "policy_conflict",
        }:
            return False

        claim = " ".join(
            part for part in (issue.description, issue.affected_claim or "") if part
        ).lower()

        challenges_classification = (
            "unable_to_assess" in claim or "unable to assess" in claim
        )

        challenges_because_of_policy_failure = any(
            check.status == "fail"
            and (
                check.rule_id.lower() in claim
                or "policy failure" in claim
                or "policy conflict" in claim
            )
            for check in analyst_assessment.policy_checks
        )

        return challenges_classification and challenges_because_of_policy_failure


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
