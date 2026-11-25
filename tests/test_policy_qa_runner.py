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
