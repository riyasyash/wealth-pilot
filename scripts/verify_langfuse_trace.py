from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langfuse import get_client

DEFAULT_TRACE_ID = "1483b5081ed786ed96b3a99cfc588451"
FIELDS = "core,basic,metadata,model,usage,metrics,trace_context"


def as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump(by_alias=True, exclude_none=False)
    if hasattr(value, "dict"):
        return value.dict(by_alias=True, exclude_none=False)
    if hasattr(value, "__dict__"):
        return vars(value)
    return {}


def get_value(data: dict[str, Any], *names: str, default=None):
    for name in names:
        if name in data and data[name] is not None:
            return data[name]
    return default


def as_number(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def fetch_observations(client, trace_id: str) -> list[dict[str, Any]]:
    response = client.api.observations.get_many(
        trace_id=trace_id,
        fields=FIELDS,
        limit=1000,
    )
    payload = as_dict(response)
    rows = payload.get("data")
    if rows is None:
        rows = getattr(response, "data", [])
    return [as_dict(row) for row in (rows or [])]


def inspect_trace(observations: list[dict[str, Any]]) -> dict[str, Any]:
    def value(row: dict[str, Any], *keys: str, default=None):
        return get_value(row, *keys, default=default)

    root_candidates = [
        row for row in observations
        if value(row, "isRootObservation", "is_root_observation", default=False)
    ]
    if not root_candidates:
        root_candidates = [
            row for row in observations
            if value(row, "parentObservationId", "parent_observation_id") is None
        ]
    root = root_candidates[0] if root_candidates else {}

    generations = [
        row for row in observations
        if str(value(row, "type", default="")).upper() == "GENERATION"
    ]
    spans = [
        row for row in observations
        if str(value(row, "type", default="")).upper() == "SPAN"
    ]

    node_spans = [
        row for row in spans
        if str(value(row, "name", default="")).startswith("node.")
    ]
    parented_node_spans = [
        row for row in node_spans
        if value(row, "parentObservationId", "parent_observation_id")
    ]
    parented_generations = [
        row for row in generations
        if value(row, "parentObservationId", "parent_observation_id")
    ]
    tool_spans = [
        row for row in observations
        if str(value(row, "type", default="")).upper() == "TOOL"
        or (
            str(value(row, "type", default="")).upper() == "SPAN"
            and any(token in str(value(row, "name", default="")).lower()
                    for token in ("tool.", "tool_", "mcp."))
        )
    ]

    generation_details = []
    token_totals = {"input": 0.0, "output": 0.0}
    token_values_found = {"input": False, "output": False}
    total_cost = 0.0
    cost_values_found = 0

    for row in generations:
        usage = as_dict(value(row, "usageDetails", "usage_details", default={}))
        cost = as_dict(value(row, "costDetails", "cost_details", default={}))
        model = value(row, "providedModelName", "provided_model_name", "model")

        input_tokens = as_number(get_value(
            usage, "input_tokens", "input", "prompt_tokens"
        ))
        output_tokens = as_number(get_value(
            usage, "output_tokens", "output", "completion_tokens"
        ))
        cost_value = as_number(get_value(
            cost, "total", "totalCost", "total_cost"
        ))
        if cost_value is None:
            cost_value = as_number(value(row, "totalCost", "total_cost"))

        if input_tokens is not None:
            token_totals["input"] += input_tokens
            token_values_found["input"] = True
        if output_tokens is not None:
            token_totals["output"] += output_tokens
            token_values_found["output"] = True
        if cost_value is not None:
            total_cost += cost_value
            cost_values_found += 1

        metadata = as_dict(value(row, "metadata", default={}))
        retry_count = as_number(get_value(metadata, "retry_count"))
        fallback_used = get_value(metadata, "fallback_used")
        breaker_state = get_value(metadata, "circuit_breaker_state")

        generation_details.append({
            "name": value(row, "name"),
            "model_present": bool(model),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost": cost_value,
            "metadata_keys": sorted(metadata.keys()),
            # Export only the three explicitly approved degradation fields.
            # Never include arbitrary metadata, prompts, completions or inputs.
            "retry_count": int(retry_count) if retry_count is not None else None,
            "fallback_used": fallback_used if isinstance(fallback_used, bool) else None,
            "circuit_breaker_state": (
                str(breaker_state).lower()
                if str(breaker_state).lower() in {"closed", "open", "half_open"}
                else None
            ),
        })

    degradation = {
        "retry_count_available": bool(generations) and all(
            item["retry_count"] is not None for item in generation_details
        ),
        "fallback_flag_available": bool(generations) and all(
            item["fallback_used"] is not None for item in generation_details
        ),
        "breaker_state_available": bool(generations) and all(
            item["circuit_breaker_state"] is not None for item in generation_details
        ),
        "retry_generations": sum(
            1 for item in generation_details if (item["retry_count"] or 0) > 0
        ),
        "fallback_generations": sum(
            1 for item in generation_details if item["fallback_used"] is True
        ),
        "breaker_state_counts": {
            state: sum(1 for item in generation_details if item["circuit_breaker_state"] == state)
            for state in ("closed", "open", "half_open")
        },
    }

    trace_context = as_dict(value(root, "traceContext", "trace_context", default={}))
    session_id = value(root, "sessionId", "session_id")
    user_id = value(root, "userId", "user_id")
    if not session_id:
        session_id = get_value(trace_context, "sessionId", "session_id")
    if not user_id:
        user_id = get_value(trace_context, "userId", "user_id")

    return {
        "observation_count": len(observations),
        "root": {
            "found": bool(root),
            "name": value(root, "name"),
            "session_id_present": bool(session_id),
            "user_id_present": bool(user_id),
        },
        "spans": {
            "total": len(spans),
            "node_spans": len(node_spans),
            "parented_node_spans": len(parented_node_spans),
            "parented_generations": len(parented_generations),
            "tool_or_mcp_spans": len(tool_spans),
            "node_names": sorted({
                str(value(row, "name")) for row in node_spans
            }),
            "tool_names": sorted({
                str(value(row, "name")) for row in tool_spans
            }),
        },
        "generations": {
            "count": len(generations),
            "all_have_model": bool(generations) and all(
                item["model_present"] for item in generation_details
            ),
            "input_tokens_available": token_values_found["input"],
            "output_tokens_available": token_values_found["output"],
            "input_tokens_total": int(token_totals["input"]),
            "output_tokens_total": int(token_totals["output"]),
            "cost_available_count": cost_values_found,
            "cost_total": round(total_cost, 10),
            "items": generation_details,
        },
        "degradation": degradation,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify Wealth Pilot's Langfuse trace without exporting prompts or PII."
    )
    parser.add_argument("--trace-id", default=DEFAULT_TRACE_ID)
    parser.add_argument("--timeout-seconds", type=int, default=90)
    parser.add_argument("--poll-interval", type=float, default=5.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    load_dotenv()

    if not os.getenv("LANGFUSE_PUBLIC_KEY") or not os.getenv("LANGFUSE_SECRET_KEY"):
        print(
            "Missing LANGFUSE_PUBLIC_KEY or LANGFUSE_SECRET_KEY. "
            "Set them in your environment or local .env file.",
            file=sys.stderr,
        )
        return 2

    client = get_client()
    deadline = time.monotonic() + max(0, args.timeout_seconds)
    observations: list[dict[str, Any]] = []

    # Langfuse ingestion is asynchronous; poll rather than assuming flush
    # means the read API is immediately consistent.
    while True:
        try:
            observations = fetch_observations(client, args.trace_id)
        except Exception as exc:
            print(
                f"Langfuse query failed: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            return 2

        if observations or time.monotonic() >= deadline:
            break
        time.sleep(max(0.5, args.poll_interval))

    report = {
        "trace_id": args.trace_id,
        "verification": inspect_trace(observations),
        "checks": {},
        "privacy": {
            "prompts_or_completions_exported": False,
            "applicant_payloads_exported": False,
            "raw_user_or_session_ids_printed": False,
        },
    }
    v = report["verification"]
    g = v["generations"]
    s = v["spans"]
    root = v["root"]

    report["checks"] = {
        "trace_root_found": root["found"],
        "nested_node_spans_found": s["parented_node_spans"] > 0,
        "nested_llm_generations_found": s["parented_generations"] > 0,
        "llm_generations_found": g["count"] > 0,
        "generation_model_names_present": g["all_have_model"],
        "input_and_output_token_usage_present": (
            g["input_tokens_available"] and g["output_tokens_available"]
        ),
        "generation_cost_present": g["cost_available_count"] > 0,
        "pseudonymized_session_id_present": root["session_id_present"],
        "pseudonymized_user_id_present": root["user_id_present"],
        "explicit_tool_or_mcp_spans_found": s["tool_or_mcp_spans"] > 0,
        "retry_count_metadata_verified": v["degradation"]["retry_count_available"],
        "fallback_metadata_verified": v["degradation"]["fallback_flag_available"],
        "circuit_breaker_state_metadata_verified": v["degradation"]["breaker_state_available"],
    }
    report["passed"] = all(report["checks"].values())

    try:
        trace_url = client.get_trace_url(trace_id=args.trace_id)
    except Exception:
        trace_url = None
    report["trace_url"] = trace_url

    rendered = json.dumps(report, indent=2)
    print(rendered)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"\nReport written to {args.output}")

    client.flush()
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
