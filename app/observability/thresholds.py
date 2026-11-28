from __future__ import annotations

from typing import Any


# Initial operational warning thresholds for the capstone KPI view.
# These are service-observability targets, not credit-policy thresholds.
KPI_ALERT_THRESHOLDS = {
    "llm_error_rate_max": 0.05,
    "llm_p95_latency_ms_max": 10_000.0,
    "llm_cost_per_request_usd_max": 0.02,
    "credit_bureau_error_rate_max": 0.05,
    "credit_bureau_p95_latency_ms_max": 5_000.0,
}


def evaluate_kpi_alerts(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    """Evaluate warning thresholds against an aggregate metrics snapshot."""
    llm = snapshot.get("overall", {})
    bureau = snapshot.get("credit_bureau", {}).get("overall", {})
    alerts: list[dict[str, Any]] = []

    def check(metric: str, observed: float | None, threshold: float) -> None:
        if observed is not None and observed > threshold:
            alerts.append({
                "metric": metric,
                "severity": "warning",
                "observed": round(float(observed), 6),
                "threshold": threshold,
                "comparison": "greater_than",
            })

    if llm.get("calls", 0):
        check(
            "llm.error_rate",
            llm.get("error_rate"),
            KPI_ALERT_THRESHOLDS["llm_error_rate_max"],
        )
        latency = llm.get("latency_ms", {})
        check(
            "llm.p95_latency_ms",
            latency.get("p95"),
            KPI_ALERT_THRESHOLDS["llm_p95_latency_ms_max"],
        )
        # Cost alerts are evaluated only when every call has a known cost.
        if llm.get("cost_complete") and llm.get("calls"):
            check(
                "llm.cost_per_request_usd",
                llm.get("cost_usd", 0.0) / llm["calls"],
                KPI_ALERT_THRESHOLDS["llm_cost_per_request_usd_max"],
            )

    if bureau.get("calls", 0):
        check(
            "credit_bureau.error_rate",
            bureau.get("error_rate"),
            KPI_ALERT_THRESHOLDS["credit_bureau_error_rate_max"],
        )
        latency = bureau.get("latency_ms", {})
        check(
            "credit_bureau.p95_latency_ms",
            latency.get("p95"),
            KPI_ALERT_THRESHOLDS["credit_bureau_p95_latency_ms_max"],
        )

    return alerts
