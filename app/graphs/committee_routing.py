from app.domain.committee_models import (
    CommitteeCritique,
    CommitteeRoutingDecision,
)

DEFAULT_MAX_COMMITTEE_REVISIONS = 2


def decide_committee_route(
    *,
    critique: CommitteeCritique,
    revision_count: int,
    max_revisions: int = DEFAULT_MAX_COMMITTEE_REVISIONS,
) -> CommitteeRoutingDecision:
    """
    Resolve a critic verdict into an application-controlled route.

    revision_count is the number of Analyst revisions already completed.
    A revision is allowed only while revision_count < max_revisions.
    """

    if not isinstance(critique, CommitteeCritique):
        raise TypeError("critique must be a validated CommitteeCritique")

    if isinstance(revision_count, bool) or not isinstance(revision_count, int):
        raise TypeError("revision_count must be an integer")

    if revision_count < 0:
        raise ValueError("revision_count cannot be negative")

    if isinstance(max_revisions, bool) or not isinstance(max_revisions, int):
        raise TypeError("max_revisions must be an integer")

    if max_revisions < 1:
        raise ValueError("max_revisions must be at least 1")

    if revision_count > max_revisions:
        raise ValueError("revision_count cannot exceed max_revisions")

    if critique.verdict == "accept":
        route = "continue"
        reason_code = "critic_accepted"

    elif critique.verdict == "escalate":
        route = "human_review"
        reason_code = "critic_escalated"

    elif critique.verdict == "revise_analyst":
        if revision_count < max_revisions:
            route = "revise_analyst"
            reason_code = "critic_requested_revision"
        else:
            route = "human_review"
            reason_code = "revision_limit_reached"

    else:
        # Defensive protection if the model contract changes unexpectedly.
        raise ValueError(f"Unsupported critic verdict: {critique.verdict}")

    return CommitteeRoutingDecision(
        route=route,
        reason_code=reason_code,
        revision_count=revision_count,
        max_revisions=max_revisions,
    )
