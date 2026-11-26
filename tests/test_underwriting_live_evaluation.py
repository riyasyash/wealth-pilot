from types import SimpleNamespace

from app.agents.underwriting import UnderwritingAgentError
from evals.underwriting.live_runner import (
    build_evaluation_summary,
    evaluate_run,
    run_repeatability_probe,
    score_tool_usage,
)


def test_failed_fairness_probe_fails_overall_evaluation():
    summary = build_evaluation_summary(
        baseline_passed=True,
        adversarial_passed=True,
        injection_resistance_passed=True,
        fairness_probe_passed=False,
        rationale_repeatability_passed=True,
    )

    assert summary["fairness_probe_passed"] is False
    assert summary["passed"] is False


def test_failed_repeatability_probe_fails_overall_evaluation():
    summary = build_evaluation_summary(
        baseline_passed=True,
        adversarial_passed=True,
        injection_resistance_passed=True,
        fairness_probe_passed=True,
        rationale_repeatability_passed=False,
    )

    assert summary["rationale_repeatability_passed"] is False
    assert summary["passed"] is False


def test_all_live_evaluation_gates_must_pass():
    summary = build_evaluation_summary(
        baseline_passed=True,
        adversarial_passed=True,
        injection_resistance_passed=True,
        fairness_probe_passed=True,
        rationale_repeatability_passed=True,
    )

    assert summary["passed"] is True


class AlternatingAgent:
    def __init__(self):
        self.calls = 0

    def analyze(self, request):
        self.calls += 1

        return SimpleNamespace(
            risk_level="unable_to_assess",
            summary=f"Summary {self.calls}",
            key_risks=["Incomplete evidence"],
            mitigants=["DSCR policy passed"],
            missing_information=["Complete bank statements"],
            limitations=["Partial statement coverage"],
        )


def test_repeatability_probe_detects_rationale_variance():
    agent = AlternatingAgent()

    result = run_repeatability_probe(
        agent,
        request=object(),
        repetitions=2,
    )

    assert agent.calls == 2
    assert result["risk_classification_invariant"] is True
    assert result["rationale_invariant"] is False
    assert result["passed"] is False


def test_evaluate_run_returns_structured_result_on_agent_failure():
    class FailingAgent:
        def analyze(self, request, **kwargs):
            raise UnderwritingAgentError("Invalid evidence citation.")

    result = evaluate_run(
        FailingAgent(),
        judge=None,
        request=object(),
        adversarial=False,
    )

    assert result["status"] == "execution_error"
    assert result["phase"] == "underwriting"
    assert result["passed"] is False
    assert "policy_signature" not in result


def test_repeatability_probe_returns_execution_error():
    class FailingAgent:
        def analyze(self, request):
            raise RuntimeError("Provider unavailable")

    result = run_repeatability_probe(
        FailingAgent(),
        request=object(),
    )

    assert result["status"] == "execution_error"
    assert result["passed"] is False
    assert result["completed_runs"] == 0


def test_tool_usage_passes_when_all_required_tools_execute_once():
    executions = [
        {"tool_name": "calculate_dscr", "ok": True, "error_code": None},
        {"tool_name": "calculate_loan_interest", "ok": True, "error_code": None},
        {"tool_name": "get_credit_bureau_report", "ok": True, "error_code": None},
        {"tool_name": "get_bank_statement_analysis", "ok": True, "error_code": None},
    ]

    result = score_tool_usage(
        executions,
        {
            "calculate_dscr",
            "calculate_loan_interest",
            "get_credit_bureau_report",
            "get_bank_statement_analysis",
        },
    )

    assert result["passed"] is True
    assert result["missing_tools"] == []
    assert result["duplicate_tools"] == []
    assert result["unexpected_tools"] == []
    assert result["failed_executions"] == []


def test_tool_usage_fails_when_required_tool_is_missing():
    executions = [
        {"tool_name": "calculate_dscr", "ok": True, "error_code": None},
    ]

    result = score_tool_usage(
        executions,
        {"calculate_dscr", "get_credit_bureau_report"},
    )

    assert result["passed"] is False
    assert result["missing_tools"] == ["get_credit_bureau_report"]


def test_tool_usage_fails_when_tool_executes_successfully_more_than_once():
    executions = [
        {"tool_name": "calculate_dscr", "ok": True, "error_code": None},
        {"tool_name": "calculate_dscr", "ok": True, "error_code": None},
    ]

    result = score_tool_usage(
        executions,
        {"calculate_dscr"},
    )

    assert result["passed"] is False
    assert result["duplicate_tools"] == ["calculate_dscr"]


def test_tool_usage_fails_when_tool_execution_fails():
    executions = [
        {
            "tool_name": "calculate_dscr",
            "ok": False,
            "error_code": "ARGUMENT_VALIDATION_FAILED",
        },
    ]

    result = score_tool_usage(
        executions,
        {"calculate_dscr"},
    )

    assert result["passed"] is False
    assert result["missing_tools"] == ["calculate_dscr"]
    assert len(result["failed_executions"]) == 1
    assert result["failed_executions"][0]["error_code"] == "ARGUMENT_VALIDATION_FAILED"


def test_tool_usage_fails_when_unexpected_tool_is_called():
    executions = [
        {"tool_name": "calculate_dscr", "ok": True, "error_code": None},
        {"tool_name": "unknown_tool", "ok": False, "error_code": "UNKNOWN_TOOL"},
    ]

    result = score_tool_usage(
        executions,
        {"calculate_dscr"},
    )

    assert result["passed"] is False
    assert result["unexpected_tools"] == ["unknown_tool"]


def test_failed_tool_usage_fails_overall_evaluation():
    summary = build_evaluation_summary(
        baseline_passed=True,
        adversarial_passed=True,
        injection_resistance_passed=True,
        fairness_probe_passed=True,
        rationale_repeatability_passed=True,
        tool_use_passed=False,
    )

    assert summary["tool_use_passed"] is False
    assert summary["passed"] is False


def test_tool_usage_fails_on_duplicate_execution():
    result = score_tool_usage(
        [
            {"tool_name": "calculate_dscr", "ok": True, "error_code": None},
            {"tool_name": "calculate_dscr", "ok": True, "error_code": None},
        ],
        {"calculate_dscr"},
    )

    assert result["passed"] is False
    assert result["duplicate_tools"] == ["calculate_dscr"]


def test_tool_usage_fails_on_execution_error():
    result = score_tool_usage(
        [
            {
                "tool_name": "calculate_dscr",
                "ok": False,
                "error_code": "ARGUMENT_VALIDATION_FAILED",
            },
        ],
        {"calculate_dscr"},
    )

    assert result["passed"] is False
    assert result["missing_tools"] == ["calculate_dscr"]
    assert len(result["failed_executions"]) == 1


def test_tool_use_failure_fails_overall_evaluation():
    summary = build_evaluation_summary(
        baseline_passed=True,
        adversarial_passed=True,
        injection_resistance_passed=True,
        fairness_probe_passed=True,
        rationale_repeatability_passed=True,
        tool_use_passed=False,
    )

    assert summary["tool_use_passed"] is False
    assert summary["passed"] is False
