import argparse
import json
import re
import statistics
from collections import Counter
from decimal import Decimal
from pathlib import Path

from dotenv import load_dotenv

from app.core.config import LLMConfig
from app.core.llm import LLMClient
from app.agents.intake import (
    IntakeAgent,
    IncompleteApplicationError,
)
from app.domain.models import IntakeChannel
from enum import Enum

load_dotenv()

DATASET = Path("data/wealthpilot/intake/records.jsonl")
OUTPUT_DIR = Path("reports/m1")

APPLICATION_FIELDS = [
    "business_name",
    "sector",
    "requested_amount_inr",
    "requested_tenor_months",
]

FINANCIAL_FIELDS = [
    "annual_revenue_inr",
    "ebitda_inr",
    "existing_debt_inr",
    "existing_annual_debt_service_inr",
    "current_assets_inr",
    "current_liabilities_inr",
    "months_operating",
    "collateral_value_inr",
]


# Field-specific evidence patterns. Evidence and the value must occur
# in the same sentence to avoid matching an unrelated amount elsewhere.
FIELD_ANCHORS = {
    "annual_revenue_inr": (
        r"\brevenue\b|"
        r"\bturnover\b|"
        r"\bannual sales\b|"
        r"\bsales\b|"
        r"\btrade volume\b|"
        r"\bgenerat\w*\b.*\bannually\b"
    ),
    "ebitda_inr": r"\bebitda\b|\boperating profit\b",
    "existing_debt_inr": (r"\bexisting debt\b|\boutstanding debt\b|\bborrowings\b"),
    "existing_annual_debt_service_inr": (
        r"\bdebt service\b|\bdebt servicing\b|\bannual debt repayment\b"
    ),
    "current_assets_inr": r"\bcurrent assets\b",
    "current_liabilities_inr": r"\bcurrent liabilities\b",
    "months_operating": (
        r"\boperat\w*\b|"
        r"\bmanufactur\w*\b|"
        r"\bsuppl\w*\b|"
        r"\bmonths of operations\b"
    ),
    "collateral_value_inr": r"\bcollateral\b|\bsecurity value\b",
}

NUMBER_TOKEN = re.compile(r"(?<!\w)(?:\d{1,3}(?:,\d{3})+|\d+)(?!\w)")

WORD_DURATION = re.compile(
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
    r"seventeen|eighteen|nineteen|twenty)\s+years?\b",
    re.IGNORECASE,
)

DURATION_IN_YEARS = re.compile(
    r"\b(?:for\s+)?(?:over|more than|about|approximately)?\s*"
    r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
    r"seventeen|eighteen|nineteen|twenty)\s+years?\b",
    re.IGNORECASE,
)

DURATION_CONTEXT = re.compile(
    r"\b(?:operat\w*|manufactur\w*|suppl\w*|business|" r"establish\w*|running)\b",
    re.IGNORECASE,
)

MONTHS_VALUE = re.compile(
    r"(?<!\w)(\d{1,3}(?:,\d{3})*|\d+)\s+months?\b",
    re.IGNORECASE,
)

MONTHS_BUSINESS_CONTEXT = re.compile(
    r"\b(?:"
    r"operat\w*|"
    r"manufactur\w*|"
    r"suppl\w*|"
    r"engag\w*|"
    r"doing business|"
    r"running\s+(?:this\s+)?(?:establishment|business|company)|"
    r"started\s+\w+|"
    r"we\s+are\s+(?:into|in)\b|"
    r"months?\s+of\s+operations"
    r")",
    re.IGNORECASE,
)


def split_sentences(text: str) -> list[str]:
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", text)
        if sentence.strip()
    ]


def numeric_tokens(text: str) -> set[str]:
    return {re.sub(r"\D", "", token) for token in NUMBER_TOKEN.findall(text)}


def classify_financial_evidence(
    text: str,
    field: str,
    expected_value,
) -> str:
    """
    Returns:
      disclosed: field-specific evidence and exact expected number found
      not_disclosed: no field-specific evidence found
      ambiguous: field mentioned, but exact numeric comparison is unsafe
    """
    if field == "months_operating":
        return classify_months_operating(text, expected_value)

    expected_digits = re.sub(r"\D", "", str(expected_value))

    for sentence in split_sentences(text):
        has_anchor = re.search(
            FIELD_ANCHORS[field],
            sentence,
            re.IGNORECASE,
        )

        if not has_anchor:
            continue

        # "Over eighteen years" is evidence of operating duration,
        # but the synthetic ground truth may use a different month count.
        if (
            field == "months_operating"
            and DURATION_IN_YEARS.search(sentence)
            and DURATION_CONTEXT.search(sentence)
        ):
            return "ambiguous"

        if expected_digits in numeric_tokens(sentence):
            return "disclosed"

        # The field is mentioned, but we cannot safely match its value.
        return "ambiguous"

    return "not_disclosed"


def classify_months_operating(text: str, expected_value) -> str:
    expected_digits = re.sub(r"\D", "", str(expected_value))

    for sentence in split_sentences(text):
        durations = MONTHS_VALUE.findall(sentence)

        if not durations:
            continue

        if not MONTHS_BUSINESS_CONTEXT.search(sentence):
            continue

        disclosed_values = [re.sub(r"\D", "", value) for value in durations]

        if expected_digits in disclosed_values:
            return "disclosed"

        return "ambiguous"

    # A duration expressed in years may be approximate relative
    # to the dataset's month-based reference value.
    for sentence in split_sentences(text):
        if DURATION_IN_YEARS.search(sentence) and DURATION_CONTEXT.search(sentence):
            return "ambiguous"

    return "not_disclosed"


def has_field_evidence(text, field, value):
    if value is None:
        return False

    text = text.casefold()

    # Only score exact numeric evidence for now.
    # Natural-language amounts and durations need separate handling.
    digits = re.sub(r"\D", "", str(value))

    if not digits or digits not in re.sub(r"\D", "", text):
        return False

    return any(phrase in text for phrase in FIELD_EVIDENCE[field])


def load_records():
    with DATASET.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def normalize(value):
    if value is None:
        return None

    if isinstance(value, Enum):
        value = value.value

    if isinstance(value, (int, float, Decimal)):
        return Decimal(str(value))

    return str(value).strip().casefold()


def explicitly_mentions_number(text, value):
    """
    Conservative evidence detector:
    score a financial value only when its exact numeric
    representation appears in the narrative.

    Values expressed using lakh/crore words or approximate
    durations are left unscored.
    """
    if value is None:
        return False

    digits = re.sub(r"\D", "", str(value))
    narrative_digits = re.sub(r"\D", "", text)

    if not digits:
        return False

    return digits in narrative_digits


def get_channel(value):
    try:
        return IntakeChannel(value)
    except ValueError as exc:
        raise ValueError(f"Unsupported channel: {value}") from exc


def evaluate_record(agent, record):
    result = {
        "record_id": record["record_id"],
        "status": "failed",
        "field_results": {},
        "financial_results": {},
        "latency_ms": None,
        "attempts": None,
        "error": None,
        "error_type": None,
        "provider_error_type": None,
        "status_code": None,
        "retryable": None,
    }

    try:
        extraction = agent.extract(
            application_text=record["raw_narrative"],
            application_id=record["application_id"],
            applicant_id=record["applicant_id"],
            channel=get_channel(record["channel"]),
        )

        result["status"] = extraction.validation_status
        result["latency_ms"] = (
            extraction.extraction_metadata.latency_ms
            if extraction.extraction_metadata
            else None
        )
        result["attempts"] = (
            extraction.extraction_metadata.attempts
            if extraction.extraction_metadata
            else None
        )

        actual = extraction.loan_application

        for field in APPLICATION_FIELDS:
            expected_value = record[field]
            actual_value = getattr(actual, field)

            passed = normalize(actual_value) == normalize(expected_value)

            result["field_results"][field] = {
                "expected": str(expected_value),
                "actual": str(actual_value),
                "correct": passed,
            }

        financials = extraction.financial_snapshot
        expected_financials = record["declared_financials"]

        for field in FINANCIAL_FIELDS:
            expected_value = expected_financials[field]
            actual_value = getattr(financials, field)

            evidence = classify_financial_evidence(
                record["raw_narrative"],
                field,
                expected_value,
            )

            if evidence == "disclosed":
                passed = normalize(actual_value) == normalize(expected_value)

                result["financial_results"][field] = {
                    "category": "disclosed",
                    "scored": True,
                    "expected": str(expected_value),
                    "actual": str(actual_value),
                    "correct": passed,
                }

            elif evidence == "not_disclosed":
                # Correct behavior is to abstain, not invent a value.
                passed = actual_value is None

                result["financial_results"][field] = {
                    "category": "not_disclosed",
                    "scored": True,
                    "expected": None,
                    "actual": str(actual_value),
                    "correct": passed,
                }

            else:
                result["financial_results"][field] = {
                    "category": "ambiguous",
                    "scored": False,
                    "reason": "Field is mentioned, but exact comparison is unsafe",
                    "actual": str(actual_value),
                }

    except IncompleteApplicationError as exc:
        result["status"] = "incomplete_application"
        result["error"] = str(exc)

    except Exception as exc:
        result["status"] = "failed"
        result["error"] = str(exc)
        result["error_type"] = type(exc).__name__
        result["provider_error_type"] = getattr(exc, "provider_error_type", None)
        result["status_code"] = getattr(exc, "status_code", None)
        result["attempts"] = getattr(exc, "attempts", None)
        result["retryable"] = getattr(exc, "retryable", None)

    return result


def summarize(results):
    total = len(results)

    successful = [
        r
        for r in results
        if r["status"]
        in (
            "validated",
            "incomplete",
            "incomplete_application",
        )
    ]

    extraction_successful = [
        r for r in results if r["status"] in ("validated", "incomplete")
    ]

    app_checks = [value for r in results for value in r["field_results"].values()]

    financial_checks = [
        value
        for r in results
        for value in r["financial_results"].values()
        if value["scored"]
    ]

    disclosed_checks = [
        value for value in financial_checks if value["category"] == "disclosed"
    ]

    abstention_checks = [
        value for value in financial_checks if value["category"] == "not_disclosed"
    ]

    ambiguous_count = sum(
        value["category"] == "ambiguous"
        for r in results
        for value in r["financial_results"].values()
    )

    latencies = [r["latency_ms"] for r in successful if r["latency_ms"] is not None]

    attempts = [r["attempts"] for r in successful if r["attempts"] is not None]

    def accuracy(checks):
        if not checks:
            return None
        return sum(x["correct"] for x in checks) / len(checks)

    return {
        "total_records": total,
        "successful_records": len(successful),
        "failed_records": total - len(successful),
        "success_rate": len(successful) / total if total else 0,
        "application_field_checks": len(app_checks),
        "application_field_accuracy": accuracy(app_checks),
        "disclosed_financial_field_checks": len(disclosed_checks),
        "disclosed_financial_extraction_accuracy": accuracy(disclosed_checks),
        "financial_abstention_checks": len(abstention_checks),
        "financial_abstention_accuracy": accuracy(abstention_checks),
        "financial_fields_ambiguous": ambiguous_count,
        "mean_latency_ms": statistics.mean(latencies) if latencies else None,
        "p50_latency_ms": statistics.median(latencies) if latencies else None,
        "p95_latency_ms": (
            sorted(latencies)[max(0, int(0.95 * len(latencies) + 0.999999) - 1)]
            if latencies
            else None
        ),
        "mean_attempts": statistics.mean(attempts) if attempts else None,
        "status_distribution": dict(Counter(r["status"] for r in results)),
        "handled_records": len(successful),
        "handling_success_rate": len(successful) / total if total else 0,
        "successful_extractions": len(extraction_successful),
        "extraction_success_rate": (len(extraction_successful) / total if total else 0),
        "technical_failures": sum(r["status"] == "failed" for r in results),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()

    records = load_records()
    selected = records[args.offset : args.offset + args.limit]

    if not selected:
        raise SystemExit("No records selected.")

    client = LLMClient(LLMConfig.from_env())
    agent = IntakeAgent(client)

    results = []

    for index, record in enumerate(selected, 1):
        print(
            f"[{index}/{len(selected)}] " f"Evaluating {record['record_id']}...",
            flush=True,
        )

        results.append(evaluate_record(agent, record))

    summary = summarize(results)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report = {
        "dataset": str(DATASET),
        "offset": args.offset,
        "limit": args.limit,
        "summary": summary,
        "results": results,
    }

    output_path = OUTPUT_DIR / f"run_{args.offset}_{args.limit}.json"

    with output_path.open("w") as f:
        json.dump(report, f, indent=2)

    print("\n=== WEALTHPILOT M1 EVALUATION ===")
    print(json.dumps(summary, indent=2))
    print(f"\nDetailed report: {output_path}")


if __name__ == "__main__":
    main()
