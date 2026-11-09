import argparse
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from enum import Enum
from pathlib import Path

from dotenv import load_dotenv

from app.agents.intake import IncompleteApplicationError, IntakeAgent
from app.core.config import LLMConfig
from app.core.llm import LLMClient
from app.domain.models import IntakeChannel

load_dotenv()

DATASET = Path("data/wealthpilot/intake/records.jsonl")
ANNOTATIONS = Path("data/wealthpilot/intake/evaluation_annotations.jsonl")
OUTPUT_DIR = Path("reports/m1")

APPLICATION_FIELDS = [
    "business_name",
    "sector",
    "requested_amount_inr",
    "requested_tenor_months",
    "purpose",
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

VALID_CLASSIFICATIONS = {"disclosed", "not_disclosed", "ambiguous"}
EXTRACTION_SUCCESS_STATUSES = {"validated", "incomplete"}
REQUEST_INFORMATION_STATUS = "incomplete_application"
TECHNICAL_FAILURE_STATUS = "failed"


def load_records():
    with DATASET.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_annotations(records, required_record_ids=None):
    """Load reviewed annotations, requiring coverage for the selected records.

    All annotation IDs must belong to the dataset. By default every dataset
    record is required; batch evaluation can pass only the selected IDs.
    """
    annotations = {}

    with ANNOTATIONS.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue

            try:
                annotation = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid annotation JSON on line {line_number}: {exc.msg}"
                ) from exc

            if not isinstance(annotation, dict):
                raise ValueError(f"Annotation on line {line_number} must be an object.")

            record_id = annotation.get("record_id")
            if not isinstance(record_id, str) or not record_id:
                raise ValueError(f"Missing record_id on annotation line {line_number}.")
            if record_id in annotations:
                raise ValueError(f"Duplicate annotation for {record_id}")
            if annotation.get("reviewed") is not True:
                raise ValueError(f"Annotation not reviewed: {record_id}")

            fields = annotation.get("financial_fields")
            if not isinstance(fields, dict) or set(fields) != set(FINANCIAL_FIELDS):
                raise ValueError(f"Incomplete financial annotations: {record_id}")

            tags = annotation.get("edge_case_tags", [])
            if not isinstance(tags, list) or not all(
                isinstance(tag, str) and tag.strip() for tag in tags
            ):
                raise ValueError(f"Invalid edge_case_tags for {record_id}")

            for field in FINANCIAL_FIELDS:
                item = fields[field]
                if not isinstance(item, dict):
                    raise ValueError(f"Invalid annotation for {record_id}/{field}")

                classification = item.get("classification")
                if classification not in VALID_CLASSIFICATIONS:
                    raise ValueError(f"Invalid classification for {record_id}/{field}")

                evidence = item.get("evidence")
                expected_value = item.get("expected_value")

                if classification in {"disclosed", "ambiguous"}:
                    if not isinstance(evidence, str) or not evidence.strip():
                        raise ValueError(f"Missing evidence for {record_id}/{field}")
                elif evidence is not None:
                    raise ValueError(
                        f"Unexpected evidence for not_disclosed field "
                        f"{record_id}/{field}"
                    )

                if classification == "disclosed":
                    if expected_value is None:
                        raise ValueError(
                            f"Missing expected value for {record_id}/{field}"
                        )
                    try:
                        parsed_value = Decimal(str(expected_value))
                    except (InvalidOperation, ValueError) as exc:
                        raise ValueError(
                            f"Invalid expected value for {record_id}/{field}"
                        ) from exc
                    if not parsed_value.is_finite():
                        raise ValueError(
                            f"Non-finite expected value for {record_id}/{field}"
                        )
                elif expected_value is not None:
                    raise ValueError(
                        f"Unexpected expected value for {record_id}/{field}"
                    )
            application_fields = annotation.get("application_fields")

            if application_fields is not None:
                if not isinstance(application_fields, dict) or set(
                    application_fields
                ) != set(APPLICATION_FIELDS):
                    raise ValueError(f"Incomplete application annotations: {record_id}")

                for field in APPLICATION_FIELDS:
                    item = application_fields[field]

                    if not isinstance(item, dict):
                        raise ValueError(
                            f"Invalid application annotation: {record_id}/{field}"
                        )

                    classification = item.get("classification")
                    if classification not in VALID_CLASSIFICATIONS:
                        raise ValueError(
                            f"Invalid application classification: {record_id}/{field}"
                        )

                    evidence = item.get("evidence")
                    expected_value = item.get("expected_value")

                    if classification in {"disclosed", "ambiguous"}:
                        if not isinstance(evidence, str) or not evidence.strip():
                            raise ValueError(
                                f"Missing application evidence: {record_id}/{field}"
                            )
                    elif evidence is not None:
                        raise ValueError(
                            f"Unexpected application evidence: {record_id}/{field}"
                        )

                    if classification == "disclosed":
                        if expected_value is None:
                            raise ValueError(
                                f"Missing application expected value: {record_id}/{field}"
                            )
                    elif expected_value is not None:
                        raise ValueError(
                            f"Unexpected application expected value: {record_id}/{field}"
                        )
            annotations[record_id] = annotation

    dataset_ids = {record["record_id"] for record in records}
    required_ids = (
        set(required_record_ids) if required_record_ids is not None else dataset_ids
    )
    unknown_required = required_ids - dataset_ids
    if unknown_required:
        raise ValueError(
            f"Required annotation IDs are not in the dataset: "
            f"{sorted(unknown_required)[:5]}"
        )
    extra_ids = set(annotations) - dataset_ids
    if extra_ids:
        raise ValueError(
            f"Annotations contain IDs not in the dataset: " f"{sorted(extra_ids)[:5]}"
        )
    missing = required_ids - set(annotations)
    if missing:
        raise ValueError(
            "Annotation coverage mismatch: "
            f"missing={len(missing)} {sorted(missing)[:5]}"
        )

    return annotations


def normalize(value):
    if value is None:
        return None
    if isinstance(value, Enum):
        value = value.value
    if isinstance(value, (int, float, Decimal)):
        return Decimal(str(value))
    return str(value).strip().casefold()


def json_value(value):
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Decimal):
        return str(value)
    return value


def score_application_fields(actual_application, annotation):
    results = {}

    application_annotations = annotation.get("application_fields", {})

    for field in APPLICATION_FIELDS:
        field_annotation = application_annotations.get(field)

        # Older annotations without application-field labels are not scored.
        if field_annotation is None:
            continue

        actual_value = getattr(actual_application, field, None)
        classification = field_annotation["classification"]

        if classification == "disclosed":
            expected_value = field_annotation["expected_value"]

            results[field] = {
                "category": "disclosed",
                "scored": True,
                "evidence": field_annotation["evidence"],
                "expected": expected_value,
                "actual": json_value(actual_value),
                "correct": (normalize(actual_value) == normalize(expected_value)),
            }

        elif classification == "not_disclosed":
            results[field] = {
                "category": "not_disclosed",
                "scored": True,
                "actual": json_value(actual_value),
                "correct": actual_value is None,
            }

        else:
            results[field] = {
                "category": "ambiguous",
                "scored": False,
                "evidence": field_annotation["evidence"],
                "actual": json_value(actual_value),
            }

    return results


def get_channel(value):
    try:
        return IntakeChannel(value)
    except ValueError as exc:
        raise ValueError(f"Unsupported channel: {value}") from exc


def score_financial_fields(actual_financials, annotation):
    results = {}

    for field in FINANCIAL_FIELDS:
        actual_value = getattr(actual_financials, field)
        field_annotation = annotation["financial_fields"][field]
        classification = field_annotation["classification"]

        if classification == "disclosed":
            expected_value = Decimal(str(field_annotation["expected_value"]))
            results[field] = {
                "category": "disclosed",
                "scored": True,
                "evidence": field_annotation["evidence"],
                "expected": str(expected_value),
                "actual": json_value(actual_value),
                "correct": normalize(actual_value) == normalize(expected_value),
            }

        elif classification == "not_disclosed":
            results[field] = {
                "category": "not_disclosed",
                "scored": True,
                "actual": json_value(actual_value),
                "correct": actual_value is None,
            }

        else:
            results[field] = {
                "category": "ambiguous",
                "scored": False,
                "evidence": field_annotation["evidence"],
                "actual": json_value(actual_value),
            }

    return results


def apply_extraction_metadata(result, metadata):
    if metadata is None:
        return

    result["provider"] = getattr(metadata, "provider", None)
    result["model"] = getattr(metadata, "model", None)
    result["latency_ms"] = getattr(metadata, "latency_ms", None)
    result["attempts"] = getattr(metadata, "attempts", None)

    result["prompt_tokens"] = getattr(metadata, "prompt_tokens", None)
    result["completion_tokens"] = getattr(metadata, "completion_tokens", None)
    result["cost_usd"] = getattr(metadata, "cost_usd", None)

    prompt_tokens = result["prompt_tokens"]
    completion_tokens = result["completion_tokens"]

    if prompt_tokens is not None and completion_tokens is not None:
        result["total_tokens"] = prompt_tokens + completion_tokens


def evaluate_record(agent, record, annotation):
    """Evaluate one intake record against its independent human annotation."""
    result = {
        "record_id": record["record_id"],
        "status": TECHNICAL_FAILURE_STATUS,
        "edge_case_tags": annotation.get("edge_case_tags", []),
        "field_results": {},
        "financial_results": {},
        "latency_ms": None,
        "attempts": None,
        "error": None,
        "error_type": None,
        "provider_error_type": None,
        "status_code": None,
        "retryable": None,
        "missing_financial_fields": [],
        "financial_information_complete": None,
        "provider": None,
        "model": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "cost_usd": None,
    }

    try:
        extraction = agent.extract(
            application_text=record["raw_narrative"],
            application_id=record["application_id"],
            applicant_id=record["applicant_id"],
            channel=get_channel(record["channel"]),
        )
        result["missing_financial_fields"] = getattr(
            extraction,
            "missing_financial_fields",
            None,
        )

        result["financial_information_complete"] = getattr(
            extraction,
            "financial_information_complete",
            None,
        )
        result["status"] = extraction.validation_status
        metadata = extraction.extraction_metadata
        apply_extraction_metadata(result, metadata)

        result["field_results"] = score_application_fields(
            extraction.loan_application,
            annotation,
        )

        result["financial_results"] = score_financial_fields(
            extraction.financial_snapshot,
            annotation,
        )

    except IncompleteApplicationError as exc:
        result["status"] = "incomplete_application"
        result["errors"] = [str(exc)]
        result["handling_success"] = True
        result["missing_application_fields"] = getattr(exc, "missing_fields", [])

        extraction = getattr(exc, "extraction", None)
        if extraction is not None:
            result["field_results"] = score_application_fields(
                extraction.loan_application,
                annotation,
            )
            result["financial_results"] = score_financial_fields(
                extraction.financial_snapshot,
                annotation,
            )

        apply_extraction_metadata(result, getattr(exc, "metadata", None))
        return result

    except Exception as exc:
        result["status"] = TECHNICAL_FAILURE_STATUS
        result["error"] = str(exc)
        result["error_type"] = type(exc).__name__
        result["provider_error_type"] = getattr(exc, "provider_error_type", None)
        result["status_code"] = getattr(exc, "status_code", None)
        result["attempts"] = getattr(exc, "attempts", None)
        result["retryable"] = getattr(exc, "retryable", None)

    return result


def summarize(results):
    total = len(results)
    extraction_successful = [
        r for r in results if r["status"] in EXTRACTION_SUCCESS_STATUSES
    ]
    request_information = [
        r for r in results if r["status"] == REQUEST_INFORMATION_STATUS
    ]
    technical_failures = [r for r in results if r["status"] == TECHNICAL_FAILURE_STATUS]
    handling_successful = extraction_successful + request_information

    app_checks = [
        value
        for result in results
        for value in result["field_results"].values()
        if value["scored"]
    ]
    financial_checks = [
        value
        for result in results
        for value in result["financial_results"].values()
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
        for result in results
        for value in result["financial_results"].values()
    )

    # Include successful LLM calls even when the application is incomplete.
    llm_calls = [r for r in results if r["latency_ms"] is not None]

    latencies = [r["latency_ms"] for r in llm_calls]
    attempts = [r["attempts"] for r in llm_calls if r["attempts"] is not None]

    prompt_token_values = [
        r.get("prompt_tokens") for r in results if r.get("prompt_tokens") is not None
    ]

    completion_token_values = [
        r.get("completion_tokens")
        for r in results
        if r.get("completion_tokens") is not None
    ]

    total_token_values = [
        r.get("total_tokens") for r in results if r.get("total_tokens") is not None
    ]

    cost_values = [r.get("cost_usd") for r in results if r.get("cost_usd") is not None]

    providers = sorted({r.get("provider") for r in results if r.get("provider")})

    models = sorted({r.get("model") for r in results if r.get("model")})

    def accuracy(checks):
        if not checks:
            return None
        return sum(bool(item["correct"]) for item in checks) / len(checks)

    def rate(count):
        return count / total if total else 0

    edge_case_records = defaultdict(list)
    for result in results:
        for tag in result.get("edge_case_tags", []):
            edge_case_records[tag].append(result)

    edge_case_summary = {}
    for tag, tagged_results in sorted(edge_case_records.items()):
        tagged_extractions = sum(
            r["status"] in EXTRACTION_SUCCESS_STATUSES for r in tagged_results
        )
        tagged_handled = sum(
            r["status"] in EXTRACTION_SUCCESS_STATUSES
            or r["status"] == REQUEST_INFORMATION_STATUS
            for r in tagged_results
        )
        edge_case_summary[tag] = {
            "records": len(tagged_results),
            "extraction_successes": tagged_extractions,
            "extraction_success_rate": (
                tagged_extractions / len(tagged_results) if tagged_results else 0
            ),
            "handling_successes": tagged_handled,
            "handling_success_rate": (
                tagged_handled / len(tagged_results) if tagged_results else 0
            ),
        }

    sorted_latencies = sorted(latencies)
    p95_latency = (
        sorted_latencies[max(0, math.ceil(0.95 * len(sorted_latencies)) - 1)]
        if sorted_latencies
        else None
    )

    return {
        "total_records": total,
        "status_distribution": dict(Counter(r["status"] for r in results)),
        "extraction_success_records": len(extraction_successful),
        "extraction_success_rate": rate(len(extraction_successful)),
        "request_information_records": len(request_information),
        "request_information_rate": rate(len(request_information)),
        "technical_failure_records": len(technical_failures),
        "technical_failure_rate": rate(len(technical_failures)),
        "handling_success_records": len(handling_successful),
        "handling_success_rate": rate(len(handling_successful)),
        "application_field_checks": len(app_checks),
        "application_field_accuracy": accuracy(app_checks),
        "disclosed_financial_field_checks": len(disclosed_checks),
        "disclosed_financial_extraction_accuracy": accuracy(disclosed_checks),
        "financial_abstention_checks": len(abstention_checks),
        "financial_abstention_accuracy": accuracy(abstention_checks),
        "financial_fields_ambiguous": ambiguous_count,
        "mean_latency_ms": statistics.mean(latencies) if latencies else None,
        "p50_latency_ms": statistics.median(latencies) if latencies else None,
        "p95_latency_ms": p95_latency,
        "mean_attempts": statistics.mean(attempts) if attempts else None,
        "edge_case_summary": edge_case_summary,
        "providers": providers,
        "models": models,
        "llm_call_records": len(llm_calls),
        "total_prompt_tokens": (
            sum(prompt_token_values) if prompt_token_values else None
        ),
        "total_completion_tokens": (
            sum(completion_token_values) if completion_token_values else None
        ),
        "total_tokens": (sum(total_token_values) if total_token_values else None),
        "token_usage_records": max(
            len(prompt_token_values),
            len(completion_token_values),
        ),
        "cost_records": len(cost_values),
        "total_cost_usd": sum(cost_values) if cost_values else None,
        "mean_cost_usd_per_call": (
            statistics.mean(cost_values) if cost_values else None
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Optional report identifier, e.g. gemini or reflection",
    )
    args = parser.parse_args()

    if args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.offset < 0:
        parser.error("--offset cannot be negative")

    records = load_records()
    selected = records[args.offset : args.offset + args.limit]

    if not selected:
        raise SystemExit("No records selected.")

    required_ids = {record["record_id"] for record in selected}
    annotations = load_annotations(records, required_ids)

    client = LLMClient(LLMConfig.from_env())
    agent = IntakeAgent(client)
    results = []

    for index, record in enumerate(selected, 1):
        print(
            f"[{index}/{len(selected)}] Evaluating {record['record_id']}...",
            flush=True,
        )
        annotation = annotations[record["record_id"]]
        results.append(evaluate_record(agent, record, annotation))

    summary = summarize(results)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report = {
        "dataset": str(DATASET),
        "annotations": str(ANNOTATIONS),
        "offset": args.offset,
        "limit": args.limit,
        "summary": summary,
        "results": results,
    }

    if args.tag and not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag):
        parser.error("--tag may contain only letters, numbers, hyphens and underscores")

    filename = (
        f"run_{args.tag}_{args.offset}_{args.limit}.json"
        if args.tag
        else f"run_{args.offset}_{args.limit}.json"
    )
    output_path = OUTPUT_DIR / filename
    if output_path.exists():
        raise SystemExit(
            f"Refusing to overwrite existing report: {output_path}. "
            "Choose a different offset/limit or move the existing report."
        )

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n=== WEALTHPILOT M1 EVALUATION ===")
    print(json.dumps(summary, indent=2))
    print(f"\nDetailed report: {output_path}")


if __name__ == "__main__":
    main()
