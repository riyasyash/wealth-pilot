from scripts.fault_injection.production_runner import SCENARIOS, run_all_scenarios, run_policy


def test_transient_recovery_uses_production_retries():
    report = run_all_scenarios()
    scenario = next(
        item for item in report["scenarios"]
        if item["scenario"] == "transient_recovery"
    )

    assert scenario["baseline"]["successes"] == 0
    assert scenario["baseline"]["provider_calls"] == 1
    assert scenario["hardened"]["successes"] == 1
    assert scenario["hardened"]["provider_calls"] == 3
    assert scenario["hardened"]["retries"] == 2


def test_persistent_outage_opens_production_circuit():
    report = run_all_scenarios()
    scenario = next(
        item for item in report["scenarios"]
        if item["scenario"] == "persistent_outage"
    )

    hardened = scenario["hardened"]
    assert hardened["provider_calls"] == 9
    assert hardened["retries"] == 6
    assert hardened["circuit_breaker_rejections"] == 2
    assert hardened["final_circuit_state"] == "open"


def test_production_circuit_recovers_after_half_open_probe():
    report = run_all_scenarios()
    scenario = next(
        item for item in report["scenarios"]
        if item["scenario"] == "circuit_recovery"
    )

    hardened = scenario["hardened"]
    assert hardened["successes"] == 2
    assert hardened["failures"] == 3
    assert hardened["provider_calls"] == 11
    assert hardened["final_circuit_state"] == "closed"


def test_permanent_provider_error_is_not_retried():
    report = run_all_scenarios()
    scenario = next(
        item for item in report["scenarios"]
        if item["scenario"] == "permanent_error"
    )

    hardened = scenario["hardened"]
    assert hardened["provider_calls"] == 1
    assert hardened["retries"] == 0
    assert hardened["final_circuit_state"] == "closed"


def test_report_discloses_mock_provider_and_missing_latency_measurements():
    report = run_all_scenarios()

    assert report["harness"]["live_provider_calls"] is False
    assert report["harness"]["latency_measurements_included"] is False
    assert report["harness"]["llm_provider_fallback_implemented"] is True


def test_baseline_disables_retries_and_circuit_breaking():
    report = run_all_scenarios()

    for scenario in report["scenarios"]:
        baseline = scenario["baseline"]
        assert baseline["retries"] == 0
        assert baseline["circuit_breaker_rejections"] == 0
        assert baseline["final_circuit_state"] == "disabled"


def test_fallback_scenario_recovers_all_requests_and_flags_usage():
    scenario = next(s for s in SCENARIOS if s.name == "provider_fallback")
    baseline = run_policy(scenario, hardened=False)
    hardened = run_policy(scenario, hardened=True)

    assert baseline["success_rate"] == 0.0
    assert hardened["success_rate"] == 1.0
    assert hardened["fallback_used_count"] == scenario.logical_requests
