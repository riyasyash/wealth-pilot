from app.observability.metrics import MetricsCollector


def test_metrics_aggregate_calls_by_run_and_agent():
    collector = MetricsCollector()

    collector.record_llm_call(
        run_id="run-1",
        agent="intake",
        model="test-model",
        latency_ms=100,
        success=True,
        input_tokens=100,
        output_tokens=50,
        cost_usd=0.002,
        attempts=1,
    )

    collector.record_llm_call(
        run_id="run-1",
        agent="intake",
        model="test-model",
        latency_ms=300,
        success=False,
        attempts=3,
    )

    collector.record_llm_call(
        run_id="run-1",
        agent="risk_reviewer",
        model="test-model",
        latency_ms=200,
        success=True,
        input_tokens=200,
        output_tokens=100,
        cost_usd=0.004,
        attempts=2,
    )

    snapshot = collector.snapshot("run-1")

    intake = snapshot["runs"]["run-1"]["agents"]["intake"]

    assert intake["calls"] == 2
    assert intake["successes"] == 1
    assert intake["failures"] == 1
    assert intake["success_rate"] == 0.5
    assert intake["input_tokens"] == 100
    assert intake["output_tokens"] == 50
    assert intake["retries"] == 2
    assert intake["cost_usd"] == 0.002
    assert intake["cost_usd"] == 0.002
    assert intake["cost_known_calls"] == 1
    assert intake["cost_unknown_calls"] == 1
    assert intake["cost_coverage"] == 0.5
    assert intake["cost_complete"] is False


def test_metrics_track_circuit_breaker_and_fallback():
    collector = MetricsCollector()

    collector.record_llm_call(
        run_id="run-1",
        agent="analyst",
        model="test-model",
        latency_ms=1,
        success=False,
        attempts=0,
        circuit_breaker_rejected=True,
    )

    snapshot = collector.snapshot("run-1")
    analyst = snapshot["runs"]["run-1"]["agents"]["analyst"]

    assert analyst["circuit_breaker_rejections"] == 1
    assert analyst["fallback_calls"] == 0
    assert analyst["fallback_rate"] == 0.0


def test_metrics_are_isolated_by_run():
    collector = MetricsCollector()

    for run_id in ("run-1", "run-2"):
        collector.record_llm_call(
            run_id=run_id,
            agent="intake",
            model="test-model",
            latency_ms=10,
            success=True,
        )

    snapshot = collector.snapshot("run-1")

    assert list(snapshot["runs"]) == ["run-1"]
    assert snapshot["overall"]["calls"] == 1


def test_metrics_reset():
    collector = MetricsCollector()

    collector.record_llm_call(
        run_id="run-1",
        agent="intake",
        model="test-model",
        latency_ms=10,
        success=True,
    )

    collector.reset()

    assert collector.snapshot()["overall"]["calls"] == 0


def test_credit_bureau_metrics_record_fallback_and_latency():
    collector = MetricsCollector()

    collector.record_credit_bureau_call(
        run_id="run-1",
        provider_id="secondary",
        latency_ms=350,
        success=True,
        attempts=4,
        fallback_used=True,
        circuit_breaker_state="closed",
    )

    snapshot = collector.snapshot("run-1")
    bureau = snapshot["credit_bureau"]["runs"]["run-1"]

    assert bureau["calls"] == 1
    assert bureau["successes"] == 1
    assert bureau["attempts"] == 4
    assert bureau["retries"] == 3
    assert bureau["fallback_calls"] == 1
    assert bureau["fallback_rate"] == 1.0
    assert bureau["providers"] == {"secondary": 1}
    assert bureau["latency_ms"]["avg"] == 350


def test_credit_bureau_metrics_are_isolated_by_run():
    collector = MetricsCollector()

    collector.record_credit_bureau_call(
        run_id="run-1",
        provider_id="primary",
        latency_ms=100,
        success=True,
    )

    collector.record_credit_bureau_call(
        run_id="run-2",
        provider_id="secondary",
        latency_ms=200,
        success=False,
        attempts=3,
        fallback_used=True,
    )

    snapshot = collector.snapshot("run-1")

    assert snapshot["credit_bureau"]["overall"]["calls"] == 1
    assert list(snapshot["credit_bureau"]["runs"]) == ["run-1"]


def test_metrics_preserve_unknown_cost():
    collector = MetricsCollector()

    collector.record_llm_call(
        run_id="run-1",
        agent="analyst",
        model="test-model",
        latency_ms=100,
        success=True,
        cost_usd=None,
    )

    metrics = collector.snapshot("run-1")["runs"]["run-1"]["agents"]["analyst"]

    assert metrics["cost_usd"] is None
    assert metrics["cost_known_calls"] == 0
    assert metrics["cost_unknown_calls"] == 1
    assert metrics["cost_coverage"] == 0.0
    assert metrics["cost_complete"] is False


def test_metrics_report_complete_cost_when_all_calls_are_priced():
    collector = MetricsCollector()

    for cost in (0.002, 0.003):
        collector.record_llm_call(
            run_id="run-1",
            agent="analyst",
            model="test-model",
            latency_ms=100,
            success=True,
            cost_usd=cost,
        )

    metrics = collector.snapshot("run-1")["runs"]["run-1"]["agents"]["analyst"]

    assert metrics["cost_usd"] == 0.005
    assert metrics["cost_known_calls"] == 2
    assert metrics["cost_unknown_calls"] == 0
    assert metrics["cost_coverage"] == 1.0
    assert metrics["cost_complete"] is True


def test_metrics_snapshot_emits_warnings_when_kpi_thresholds_are_exceeded():
    collector = MetricsCollector()
    collector.record_llm_call(
        run_id="run-1",
        agent="analyst",
        model="test-model",
        latency_ms=12_000,
        success=False,
        cost_usd=0.03,
    )
    collector.record_credit_bureau_call(
        run_id="run-1",
        provider_id="primary",
        latency_ms=6_000,
        success=False,
    )

    snapshot = collector.snapshot("run-1")
    alert_metrics = {alert["metric"] for alert in snapshot["alerts"]}

    assert alert_metrics == {
        "llm.error_rate",
        "llm.p95_latency_ms",
        "llm.cost_per_request_usd",
        "credit_bureau.error_rate",
        "credit_bureau.p95_latency_ms",
    }
    assert snapshot["alert_thresholds"]["llm_error_rate_max"] == 0.05
    assert all(alert["severity"] == "warning" for alert in snapshot["alerts"])


def test_unknown_llm_cost_does_not_create_a_false_cost_alert():
    collector = MetricsCollector()
    collector.record_llm_call(
        run_id="run-1",
        agent="analyst",
        model="test-model",
        latency_ms=100,
        success=True,
        cost_usd=None,
    )

    snapshot = collector.snapshot("run-1")

    assert "llm.cost_per_request_usd" not in {
        alert["metric"] for alert in snapshot["alerts"]
    }
