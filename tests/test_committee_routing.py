import pytest

from app.domain.committee_models import (
    CommitteeCritique,
    CommitteeRoutingDecision,
)
from app.graphs.committee_routing import (
    DEFAULT_MAX_COMMITTEE_REVISIONS,
    decide_committee_route,
)


def critique(verdict: str) -> CommitteeCritique:
    return CommitteeCritique(
        verdict=verdict,
        issues=[],
        reasoning="Committee assessment completed.",
    )


def test_accept_routes_to_continue():
    result = decide_committee_route(
        critique=critique("accept"),
        revision_count=0,
    )

    assert result.route == "continue"
    assert result.reason_code == "critic_accepted"


def test_revision_request_routes_to_analyst():
    result = decide_committee_route(
        critique=critique("revise_analyst"),
        revision_count=0,
    )

    assert result.route == "revise_analyst"
    assert result.reason_code == "critic_requested_revision"
    assert result.revision_count == 0


def test_revision_allowed_until_limit():
    result = decide_committee_route(
        critique=critique("revise_analyst"),
        revision_count=DEFAULT_MAX_COMMITTEE_REVISIONS - 1,
    )

    assert result.route == "revise_analyst"


def test_revision_limit_forces_human_review():
    result = decide_committee_route(
        critique=critique("revise_analyst"),
        revision_count=DEFAULT_MAX_COMMITTEE_REVISIONS,
    )

    assert result.route == "human_review"
    assert result.reason_code == "revision_limit_reached"


def test_escalation_routes_to_human_review():
    result = decide_committee_route(
        critique=critique("escalate"),
        revision_count=0,
    )

    assert result.route == "human_review"
    assert result.reason_code == "critic_escalated"


def test_custom_revision_limit_is_respected():
    result = decide_committee_route(
        critique=critique("revise_analyst"),
        revision_count=1,
        max_revisions=3,
    )

    assert result.route == "revise_analyst"
    assert result.max_revisions == 3


@pytest.mark.parametrize("revision_count", [-1, 3])
def test_rejects_invalid_revision_count(revision_count):
    with pytest.raises(ValueError):
        decide_committee_route(
            critique=critique("accept"),
            revision_count=revision_count,
            max_revisions=2,
        )


@pytest.mark.parametrize("max_revisions", [0, -1])
def test_rejects_invalid_revision_limit(max_revisions):
    with pytest.raises(ValueError):
        decide_committee_route(
            critique=critique("accept"),
            revision_count=0,
            max_revisions=max_revisions,
        )


def test_rejects_unvalidated_critique():
    with pytest.raises(TypeError, match="validated CommitteeCritique"):
        decide_committee_route(
            critique={"verdict": "accept"},
            revision_count=0,
        )


def test_returns_typed_routing_decision():
    result = decide_committee_route(
        critique=critique("accept"),
        revision_count=0,
    )

    assert isinstance(result, CommitteeRoutingDecision)
