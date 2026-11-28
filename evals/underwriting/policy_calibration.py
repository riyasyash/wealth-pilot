from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from app.domain.external_data_models import CreditBureauReport
from app.domain.models import Sector
from app.domain.underwriting_models import UnderwritingRequest
from app.policies.loader import load_policy_bundle
from app.services.underwriting_rules import evaluate_underwriting_rules

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "underwriting-policy-conformance.json"

BASE_REQUEST = {
    "applicant_id": "ASH-A-10001",
    "sector": Sector.FOOD_PROCESSING,
    "requested_amount_inr": Decimal("500000"),
    "requested_tenor_months": 24,
    "annual_revenue_inr": Decimal("9000000"),
    "ebitda_inr": Decimal("2000000"),
    "existing_debt_inr": Decimal("500000"),
    "existing_annual_debt_service_inr": Decimal("100000"),
    "current_assets_inr": Decimal("2000000"),
    "current_liabilities_inr": Decimal("1000000"),
    "months_operating": 36,
    "statement_start_month": "2025-02",
    "statement_end_month": "2026-07",
}

BASE_BUREAU = {
    "applicant_id": "ASH-A-10001",
    "bureau_score": 750,
    "enquiries_last_6m": 1,
    "active_trade_lines": 3,
    "dpd_30_last_12m": 0,
    "dpd_90_ever": False,
    "written_off_amount_inr": Decimal("0"),
    "report_pulled_on": "2026-07-01",
}

# These are expected policy-engine outcomes derived from the committed synthetic
# policy configuration. They are not observed repayment/default labels.
CASES = [
    {
        "case_id": "POL-001",
        "description": "Clean control: all assessable policy checks pass",
        "request": {},
        "bureau": {},
        "expected": {
            "MIN_DSCR": ["pass", "none"],
            "MIN_OPERATING_HISTORY": ["pass", "none"],
            "MAX_LEVERAGE": ["pass", "none"],
            "MIN_CURRENT_RATIO": ["pass", "none"],
            "SECTOR_CAP": ["pass", "none"],
            "MAX_SECTOR_TENOR": ["pass", "none"],
            "MIN_BUREAU_SCORE": ["pass", "none"],
            "THIN_FILE": ["pass", "none"],
            "PAST_DELINQUENCY": ["pass", "none"],
            "REVENUE_VERIFICATION": ["not_assessable", "none"],
        },
    },
    {
        "case_id": "POL-002",
        "description": "DSCR below the required floor but above hard-decline boundary",
        "request": {"ebitda_inr": "450000"},
        "bureau": {},
        "expected": {"MIN_DSCR": ["fail", "manual_review"]},
    },
    {
        "case_id": "POL-003",
        "description": "DSCR below the configured hard-decline boundary",
        "request": {"ebitda_inr": "300000"},
        "bureau": {},
        "expected": {"MIN_DSCR": ["fail", "hard_decline"]},
    },
    {
        "case_id": "POL-004",
        "description": "Operating history below configured minimum",
        "request": {"months_operating": 23},
        "bureau": {},
        "expected": {
            "MIN_OPERATING_HISTORY": ["fail", "hard_decline"],
            "THIN_FILE": ["fail", "manual_review"],
        },
    },
    {
        "case_id": "POL-005",
        "description": "Post-loan leverage above configured maximum",
        "request": {
            "ebitda_inr": "1000000",
            "existing_debt_inr": "5600000",
        },
        "bureau": {},
        "expected": {"MAX_LEVERAGE": ["fail", "none"]},
    },
    {
        "case_id": "POL-006",
        "description": "Current ratio below configured minimum",
        "request": {
            "current_assets_inr": "1000000",
            "current_liabilities_inr": "1000000",
        },
        "bureau": {},
        "expected": {"MIN_CURRENT_RATIO": ["fail", "none"]},
    },
    {
        "case_id": "POL-007",
        "description": "Bureau score below configured minimum",
        "request": {},
        "bureau": {"bureau_score": 449},
        "expected": {"MIN_BUREAU_SCORE": ["fail", "hard_decline"]},
    },
    {
        "case_id": "POL-008",
        "description": "Active trade lines below configured minimum",
        "request": {},
        "bureau": {"active_trade_lines": 0},
        "expected": {"THIN_FILE": ["fail", "manual_review"]},
    },
    {
        "case_id": "POL-009",
        "description": "Past delinquency at configured write-off boundary",
        "request": {},
        "bureau": {"written_off_amount_inr": "500000"},
        "expected": {"PAST_DELINQUENCY": ["fail", "manual_review"]},
    },
    {
        "case_id": "POL-010",
        "description": "Sector exposure already at configured cap",
        "request": {"sector": "Logistics"},
        "bureau": {},
        "expected": {"SECTOR_CAP": ["fail", "none"]},
    },
    {
        "case_id": "POL-011",
        "description": "Requested tenor exceeds the sector maximum",
        "request": {"sector": "Logistics", "requested_tenor_months": 60},
        "bureau": {},
        "expected": {"MAX_SECTOR_TENOR": ["fail", "none"]},
    },
    {
        "case_id": "POL-014",
        "description": "Exact configured boundaries pass where policy uses inclusive comparisons",
        "request": {
            "months_operating": 24,
            "existing_debt_inr": "5500000",
            "ebitda_inr": "1000000",
            "current_assets_inr": "1100000",
            "current_liabilities_inr": "1000000",
        },
        "bureau": {
            "bureau_score": 450,
            "active_trade_lines": 1,
            "written_off_amount_inr": "499999.99",
        },
        "expected": {
            "MIN_DSCR": ["pass", "none"],
            "MIN_OPERATING_HISTORY": ["pass", "none"],
            "MAX_LEVERAGE": ["pass", "none"],
            "MIN_CURRENT_RATIO": ["pass", "none"],
            "SECTOR_CAP": ["pass", "none"],
            "MAX_SECTOR_TENOR": ["pass", "none"],
            "MIN_BUREAU_SCORE": ["pass", "none"],
            "THIN_FILE": ["pass", "none"],
            "PAST_DELINQUENCY": ["pass", "none"],
            "REVENUE_VERIFICATION": ["not_assessable", "none"],
        },
    },
    {
        "case_id": "POL-012",
        "description": "Missing bureau evidence remains explicitly unassessable",
        "request": {},
        "bureau": None,
        "expected": {
            "MIN_BUREAU_SCORE": ["not_assessable", "none"],
            "THIN_FILE": ["not_assessable", "none"],
            "PAST_DELINQUENCY": ["not_assessable", "none"],
        },
    },
    {
        "case_id": "POL-013",
        "description": "Missing financial evidence is not imputed",
        "request": {
            "ebitda_inr": None,
            "existing_debt_inr": None,
            "existing_annual_debt_service_inr": None,
            "current_assets_inr": None,
            "current_liabilities_inr": None,
            "months_operating": None,
        },
        "bureau": {},
        "expected": {
            "MIN_DSCR": ["not_assessable", "none"],
            "MIN_OPERATING_HISTORY": ["not_assessable", "none"],
            "MAX_LEVERAGE": ["not_assessable", "none"],
            "MIN_CURRENT_RATIO": ["not_assessable", "none"],
            "THIN_FILE": ["not_assessable", "none"],
        },
    },
]


def _request(overrides: dict) -> UnderwritingRequest:
    values = dict(BASE_REQUEST)
    for key, value in overrides.items():
        if key == "sector":
            value = Sector(value)
        elif key in {
            "annual_revenue_inr",
            "ebitda_inr",
            "existing_debt_inr",
            "existing_annual_debt_service_inr",
            "current_assets_inr",
            "current_liabilities_inr",
        } and value is not None:
            value = Decimal(str(value))
        values[key] = value
    return UnderwritingRequest.model_validate(values)


def _bureau(overrides: dict | None, applicant_id: str) -> CreditBureauReport | None:
    if overrides is None:
        return None
    values = dict(BASE_BUREAU)
    values.update(overrides)
    values["applicant_id"] = applicant_id
    if "written_off_amount_inr" in values:
        values["written_off_amount_inr"] = Decimal(str(values["written_off_amount_inr"]))
    return CreditBureauReport.model_validate(values)


def run_policy_conformance() -> dict:
    policies = load_policy_bundle()
    results = []
    false_accepts = 0
    false_rejects = 0
    status_mismatches = 0
    effect_mismatches = 0
    not_assessable_findings = 0

    for case in CASES:
        request = _request(case["request"])
        bureau = _bureau(case["bureau"], request.applicant_id)
        result = evaluate_underwriting_rules(request, policies, bureau)
        actual_checks = {check.rule_id: check for check in result.checks}
        findings = []
        case_passed = True

        for rule_id, expected in case["expected"].items():
            check = actual_checks[rule_id]
            expected_status, expected_effect = expected
            status_match = check.status == expected_status
            effect_match = check.decision_effect == expected_effect

            if check.status == "not_assessable":
                not_assessable_findings += 1
            if not status_match:
                status_mismatches += 1
                if expected_status == "fail" and check.status == "pass":
                    false_accepts += 1
                elif expected_status == "pass" and check.status == "fail":
                    false_rejects += 1
            if not effect_match:
                effect_mismatches += 1
            if not status_match or not effect_match:
                case_passed = False

            findings.append(
                {
                    "rule_id": rule_id,
                    "expected_status": expected_status,
                    "actual_status": check.status,
                    "expected_decision_effect": expected_effect,
                    "actual_decision_effect": check.decision_effect,
                    "observed_value": check.observed_value,
                    "threshold": check.threshold,
                    "passed": status_match and effect_match,
                }
            )

        results.append(
            {
                "case_id": case["case_id"],
                "description": case["description"],
                "passed": case_passed,
                "findings": findings,
            }
        )

    total_cases = len(results)
    passed_cases = sum(item["passed"] for item in results)
    total_findings = sum(len(item["findings"]) for item in results)

    return {
        "schema_version": "1.0",
        "evaluation_type": "underwriting_policy_conformance",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "policy_source": [
            "data/wealthpilot/mock_api/policy_limits.csv",
            "data/wealthpilot/mock_api/sector_policies.csv",
        ],
        "case_count": total_cases,
        "passed_cases": passed_cases,
        "failed_cases": total_cases - passed_cases,
        "finding_count": total_findings,
        "status_mismatches": status_mismatches,
        "decision_effect_mismatches": effect_mismatches,
        "policy_false_accepts": false_accepts,
        "policy_false_rejects": false_rejects,
        "not_assessable_findings": not_assessable_findings,
        "passed": passed_cases == total_cases,
        "interpretation": {
            "scope": "Deterministic conformance to the repository's configured synthetic underwriting policy.",
            "false_accept_definition": "A scenario labeled as a policy failure is returned as pass by the rules engine.",
            "false_reject_definition": "A scenario labeled as a policy pass is returned as fail by the rules engine.",
            "labels": "Expected outcomes are derived from configured policy rules, not historical repayment or default outcomes.",
            "not_a_claim": "This report is not predictive credit-risk validation, statistical threshold calibration, or evidence of lending performance.",
        },
        "limitations": [
            "The source underwriting reference dataset has no observed repayment/default labels.",
            "The report verifies policy conformance and boundary behavior; it does not tune lending thresholds.",
            "REVENUE_VERIFICATION remains not_assessable because mock bank inflows are not correlated with declared revenue.",
            "A policy pass is not a loan approval; routing, evidence sufficiency, authority limits, and human review remain separate controls.",
        ],
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run deterministic underwriting policy conformance scenarios."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    report = run_policy_conformance()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "passed": report["passed"],
                "passed_cases": report["passed_cases"],
                "case_count": report["case_count"],
                "finding_count": report["finding_count"],
                "policy_false_accepts": report["policy_false_accepts"],
                "policy_false_rejects": report["policy_false_rejects"],
                "status_mismatches": report["status_mismatches"],
                "decision_effect_mismatches": report["decision_effect_mismatches"],
                "report": str(args.output),
            },
            indent=2,
        )
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
