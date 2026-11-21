from scripts.fault_injection.report import build_report
from scripts.fault_injection.runner import run_all_scenarios


def get_scenario(report, name):
    return next(
        scenario for scenario in report["scenarios"] if scenario["scenario"] == name
    )


def test_transient_recovery_succeeds_with_retries():
    report = run_all_scenarios()
    scenario = get_scenario(report, "transient_recovery")

    assert scenario["baseline"]["successes"] == 0
    assert scenario["hardened"]["successes"] == 1
    assert scenario["hardened"]["provider_attempts"] == 3
    assert scenario["hardened"]["retries"] == 2


def test_persistent_outage_is_contained_by_circuit_breaker():
    report = run_all_scenarios()
    scenario = get_scenario(report, "persistent_outage")

    baseline = scenario["baseline"]
    hardened = scenario["hardened"]

    assert baseline["provider_calls"] == 5
    assert hardened["provider_calls"] == 9

    assert hardened["circuit_breaker_rejections"] == 2
    assert hardened["final_circuit_state"] == "open"

    assert hardened["provider_attempts"] == 9
    assert hardened["failures"] == 5


def test_rate_limit_recovers_after_retries():
    report = run_all_scenarios()
    scenario = get_scenario(report, "rate_limit")

    assert scenario["hardened"]["successes"] == 1
    assert scenario["hardened"]["retries"] == 2


def test_timeout_recovers_after_retries():
    report = run_all_scenarios()
    scenario = get_scenario(report, "timeout")

    assert scenario["hardened"]["successes"] == 1
    assert scenario["hardened"]["retries"] == 2


def test_circuit_breaker_recovers_after_cooldown():
    report = run_all_scenarios()
    scenario = get_scenario(report, "circuit_recovery")

    hardened = scenario["hardened"]

    assert hardened["failures"] == 3
    assert hardened["successes"] == 2
    assert hardened["final_circuit_state"] == "closed"


def test_permanent_errors_are_not_retried():
    report = run_all_scenarios()
    scenario = get_scenario(report, "permanent_error")

    assert scenario["hardened"]["provider_attempts"] == 1
    assert scenario["hardened"]["retries"] == 0
    assert scenario["hardened"]["failures"] == 1


def test_no_fallback_is_claimed():
    report = run_all_scenarios()

    assert report["harness"]["fallback_implemented"] is False

    for scenario in report["scenarios"]:
        assert scenario["hardened"]["fallback_calls"] == 0
        assert scenario["hardened"]["fallback_rate"] == 0.0


def test_latency_is_deterministic_and_explicitly_modeled():
    report = run_all_scenarios()
    scenario = get_scenario(report, "transient_recovery")

    assert report["harness"]["latency_model"]["type"] == ("deterministic_simulation")
    assert (
        report["harness"]["latency_model"]["includes_live_provider_measurements"]
        is False
    )

    # Baseline: one 100ms provider call.
    assert scenario["baseline"]["modeled_latency_ms"]["avg"] == 100.0

    # Hardened: 3 provider calls + 2s + 4s retry backoff.
    assert scenario["hardened"]["modeled_latency_ms"]["avg"] == 6300.0


def test_circuit_rejections_add_no_provider_latency():
    report = run_all_scenarios()
    scenario = get_scenario(report, "persistent_outage")

    hardened = scenario["hardened"]

    assert hardened["circuit_breaker_rejections"] == 2
    assert hardened["modeled_latency_ms"]["avg"] == 3780.0


def test_report_includes_latency_comparison():
    report = build_report()
    scenario = get_scenario(report, "transient_recovery")

    comparison = scenario["comparison"]

    assert comparison["modeled_avg_latency_delta_ms"] == 6200.0
    assert comparison["modeled_p95_latency_delta_ms"] == 6200.0
