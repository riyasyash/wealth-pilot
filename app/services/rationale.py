from __future__ import annotations

from app.domain.evidence_models import EvidenceSufficiency
from app.domain.policy_models import RuleEvaluation


def build_canonical_rationale(
    *,
    risk_level: str,
    policy_checks: list[RuleEvaluation],
    evidence_sufficiency: EvidenceSufficiency,
) -> dict[str, str | list[str]]:
    """
    Render the rationale from application-generated findings.

    The LLM may analyze evidence, but it cannot reorder, omit, or rewrite
    authoritative policy findings in the final rationale.
    """

    ordered_checks = sorted(policy_checks, key=lambda check: check.rule_id)

    failed_checks = [
        check.explanation for check in ordered_checks if check.status == "fail"
    ]

    unassessed_checks = [
        check.explanation
        for check in ordered_checks
        if check.status == "not_assessable"
    ]

    passed_checks = [
        check.explanation for check in ordered_checks if check.status == "pass"
    ]

    evidence_reasons = (
        evidence_sufficiency.reasons
        if evidence_sufficiency.status != "sufficient"
        else []
    )

    key_risks = sorted(set(failed_checks + unassessed_checks + evidence_reasons))
    mitigants = sorted(set(passed_checks))
    missing_information = sorted(set(unassessed_checks + evidence_reasons))
    limitations = sorted(set(evidence_sufficiency.limitations))

    summary = (
        f"Risk classification: {risk_level}. "
        f"Evidence sufficiency: {evidence_sufficiency.status}."
    )

    if evidence_reasons:
        summary += " " + " ".join(sorted(set(evidence_reasons)))

    return {
        "summary": summary,
        "key_risks": key_risks,
        "mitigants": mitigants,
        "missing_information": missing_information,
        "limitations": limitations,
    }
