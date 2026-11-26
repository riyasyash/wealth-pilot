from types import SimpleNamespace

from app.agents.underwriting import UnderwritingAgentError
from evals.underwriting.live_runner import (
    build_evaluation_summary,
    evaluate_run,
    run_repeatability_probe,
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