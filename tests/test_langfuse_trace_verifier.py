from scripts.verify_langfuse_trace import inspect_trace


def test_trace_verifier_reports_only_allowlisted_degradation_metadata():
    observations = [
        {
            "type": "SPAN",
            "name": "wealth-pilot-underwriting",
            "isRootObservation": True,
            "sessionId": "pseudonym-session",
            "userId": "pseudonym-user",
        },
        {
            "type": "SPAN",
            "name": "node.risk_scoring",
            "parentObservationId": "root",
        },
        {
            "type": "GENERATION",
            "name": "llm.completion",
            "parentObservationId": "node",
            "providedModelName": "test-model",
            "usageDetails": {"input_tokens": 10, "output_tokens": 5},
            "costDetails": {"total": 0.001},
            "metadata": {
                "retry_count": 2,
                "fallback_used": True,
                "circuit_breaker_state": "half_open",
                "provider": "test-provider",
                "private_unapproved_field": "must-not-be-exported",
            },
        },
        {
            "type": "SPAN",
            "name": "tool.get_credit_bureau_report",
            "parentObservationId": "node",
        },
    ]

    report = inspect_trace(observations)

    assert report["degradation"]["retry_count_available"] is True
    assert report["degradation"]["fallback_flag_available"] is True
    assert report["degradation"]["breaker_state_available"] is True
    assert report["degradation"]["retry_generations"] == 1
    assert report["degradation"]["fallback_generations"] == 1
    assert report["degradation"]["breaker_state_counts"]["half_open"] == 1

    generation = report["generations"]["items"][0]
    assert generation["retry_count"] == 2
    assert generation["fallback_used"] is True
    assert generation["circuit_breaker_state"] == "half_open"
    assert "private_unapproved_field" not in generation


def test_trace_verifier_fails_degradation_evidence_when_fields_are_missing():
    report = inspect_trace([
        {
            "type": "GENERATION",
            "name": "llm.completion",
            "providedModelName": "test-model",
            "metadata": {
                "retry_count": 0,
                "fallback_used": False,
            },
        }
    ])

    assert report["degradation"]["retry_count_available"] is True
    assert report["degradation"]["fallback_flag_available"] is True
    assert report["degradation"]["breaker_state_available"] is False
