from __future__ import annotations

import math
import threading
from collections import defaultdict
from typing import Any

from app.observability.thresholds import (
    KPI_ALERT_THRESHOLDS,
    evaluate_kpi_alerts,
)


class MetricsCollector:
    """Thread-safe in-process LLM metrics grouped by run and agent."""

    def __init__(self):
        self._lock = threading.Lock()
        self._records: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        self._bureau_records: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def record_llm_call(
        self,
        *,
        run_id: str,
        agent: str,
        model: str,
        latency_ms: float,
        success: bool,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        cost_usd: float | None = None,
        attempts: int = 1,
        circuit_breaker_rejected: bool = False,
        fallback_used: bool = False,
        cost_source: str = "unavailable",
    ) -> None:
        record = {
            "model": model,
            "latency_ms": max(0.0, float(latency_ms)),
            "success": bool(success),
            "input_tokens": input_tokens or 0,
            "output_tokens": output_tokens or 0,
            "cost_usd": (float(cost_usd) if cost_usd is not None else None),
            "cost_source": cost_source,
            "attempts": max(0, int(attempts)),
            "retries": max(0, int(attempts) - 1),
            "circuit_breaker_rejected": bool(circuit_breaker_rejected),
            "fallback_used": bool(fallback_used),
        }

        with self._lock:
            self._records[(run_id, agent)].append(record)

    @staticmethod
    def _percentile(values: list[float], percentile: float) -> float:
        if not values:
            return 0.0

        ordered = sorted(values)
        index = max(0, math.ceil(percentile * len(ordered)) - 1)
        return round(ordered[index], 2)

    @classmethod
    def _aggregate(cls, records: list[dict[str, Any]]) -> dict[str, Any]:
        total = len(records)
        successes = sum(record["success"] for record in records)
        failures = total - successes
        latencies = [record["latency_ms"] for record in records]
        known_costs = [
            record["cost_usd"] for record in records if record["cost_usd"] is not None
        ]

        known_cost_calls = len(known_costs)
        unknown_cost_calls = total - known_cost_calls
        cost_sources = defaultdict(int)
        for record in records:
            cost_sources[record["cost_source"]] += 1
        return {
            "calls": total,
            "successes": successes,
            "failures": failures,
            "success_rate": round(successes / total, 4) if total else 0.0,
            "error_rate": round(failures / total, 4) if total else 0.0,
            "input_tokens": sum(r["input_tokens"] for r in records),
            "output_tokens": sum(r["output_tokens"] for r in records),
            "total_tokens": sum(
                r["input_tokens"] + r["output_tokens"] for r in records
            ),
            "cost_usd": (round(sum(known_costs), 8) if known_costs else None),
            "cost_sources": dict(cost_sources),
            "cost_known_calls": known_cost_calls,
            "cost_unknown_calls": unknown_cost_calls,
            "cost_coverage": (round(known_cost_calls / total, 4) if total else 0.0),
            "cost_complete": (known_cost_calls == total if total else False),
            "latency_ms": {
                "avg": round(sum(latencies) / total, 2) if total else 0.0,
                "p95": cls._percentile(latencies, 0.95),
                "max": round(max(latencies), 2) if latencies else 0.0,
            },
            "retries": sum(r["retries"] for r in records),
            "circuit_breaker_rejections": sum(
                r["circuit_breaker_rejected"] for r in records
            ),
            "fallback_calls": sum(r["fallback_used"] for r in records),
            "fallback_rate": (
                round(sum(r["fallback_used"] for r in records) / total, 4)
                if total
                else 0.0
            ),
            "models": sorted({r["model"] for r in records}),
        }

    def snapshot(self, run_id: str | None = None) -> dict[str, Any]:
        """Return a consistent metrics snapshot, optionally scoped to one run."""

        # Copy both metric stores under the same lock so the snapshot
        # represents a consistent view of the collector.
        with self._lock:
            records_by_key = {
                key: list(records)
                for key, records in self._records.items()
                if run_id is None or key[0] == run_id
            }

            bureau_records_by_run = {
                current_run: list(records)
                for current_run, records in self._bureau_records.items()
                if run_id is None or current_run == run_id
            }

        by_run: dict[str, dict[str, Any]] = defaultdict(dict)
        all_records = []

        for (record_run_id, agent), records in records_by_key.items():
            by_run[record_run_id][agent] = self._aggregate(records)
            all_records.extend(records)

        all_bureau_records = [
            record for records in bureau_records_by_run.values() for record in records
        ]

        snapshot = {
            "overall": self._aggregate(all_records),
            "runs": {
                current_run: {
                    "overall": self._aggregate(
                        [
                            record
                            for (record_run, _), records in records_by_key.items()
                            if record_run == current_run
                            for record in records
                        ]
                    ),
                    "agents": agents,
                }
                for current_run, agents in by_run.items()
            },
            "credit_bureau": {
                "overall": self._aggregate_bureau(all_bureau_records),
                "runs": {
                    current_run: self._aggregate_bureau(records)
                    for current_run, records in bureau_records_by_run.items()
                },
            },
        }
        snapshot["alert_thresholds"] = dict(KPI_ALERT_THRESHOLDS)
        snapshot["alerts"] = evaluate_kpi_alerts(snapshot)
        return snapshot

    def reset(self) -> None:
        """Clear collected metrics. Intended for tests and controlled resets."""
        with self._lock:
            self._records.clear()
            self._bureau_records.clear()

    def record_credit_bureau_call(
        self,
        *,
        run_id: str,
        provider_id: str,
        latency_ms: float,
        success: bool,
        attempts: int = 1,
        fallback_used: bool = False,
        circuit_breaker_state: str = "unknown",
    ) -> None:
        record = {
            "provider_id": provider_id,
            "latency_ms": max(0.0, float(latency_ms)),
            "success": bool(success),
            "attempts": max(0, int(attempts)),
            "retries": max(0, int(attempts) - 1),
            "fallback_used": bool(fallback_used),
            "circuit_breaker_state": circuit_breaker_state,
        }

        with self._lock:
            self._bureau_records[run_id].append(record)

    @staticmethod
    def _aggregate_bureau(records: list[dict[str, Any]]) -> dict[str, Any]:
        total = len(records)
        successes = sum(record["success"] for record in records)
        latencies = [record["latency_ms"] for record in records]

        providers = defaultdict(int)
        breaker_states = defaultdict(int)

        for record in records:
            providers[record["provider_id"]] += 1
            breaker_states[record["circuit_breaker_state"]] += 1

        return {
            "calls": total,
            "successes": successes,
            "failures": total - successes,
            "success_rate": round(successes / total, 4) if total else 0.0,
            "error_rate": round((total - successes) / total, 4) if total else 0.0,
            "attempts": sum(record["attempts"] for record in records),
            "retries": sum(record["retries"] for record in records),
            "fallback_calls": sum(record["fallback_used"] for record in records),
            "fallback_rate": (
                round(sum(record["fallback_used"] for record in records) / total, 4)
                if total
                else 0.0
            ),
            "latency_ms": {
                "avg": round(sum(latencies) / total, 2) if total else 0.0,
                "p95": MetricsCollector._percentile(latencies, 0.95),
                "max": round(max(latencies), 2) if latencies else 0.0,
            },
            "providers": dict(providers),
            "circuit_breaker_states": dict(breaker_states),
        }


metrics_collector = MetricsCollector()
