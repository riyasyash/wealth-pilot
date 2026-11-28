from evals.policy_qa.runner import build_parser


def test_query_expansion_is_disabled_by_default():
    parser = build_parser()

    args = parser.parse_args(
        [
            "--output",
            "reports/evaluation/test.json",
        ]
    )

    assert args.enable_query_expansion is False


def test_query_expansion_can_be_enabled():
    parser = build_parser()

    args = parser.parse_args(
        [
            "--output",
            "reports/evaluation/test.json",
            "--enable-query-expansion",
        ]
    )

    assert args.enable_query_expansion is True


from pathlib import Path

from evals.policy_qa.runner import PROJECT_ROOT, portable_report_path
from evals.policy_qa.retrieval_runner import portable_report_path as portable_retrieval_path


def test_report_paths_are_repository_relative_for_project_files():
    path = PROJECT_ROOT / "data" / "wealthpilot" / "eval" / "golden_set.json"
    assert portable_report_path(path) == "data/wealthpilot/eval/golden_set.json"
    assert portable_retrieval_path(path) == "data/wealthpilot/eval/golden_set.json"


def test_report_paths_do_not_leak_external_host_paths(tmp_path):
    path = tmp_path / "private-user-directory" / "golden_set.json"
    assert portable_report_path(path) == "external/golden_set.json"
    assert portable_retrieval_path(path) == "external/golden_set.json"
