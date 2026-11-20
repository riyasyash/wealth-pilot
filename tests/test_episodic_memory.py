import pytest

from app.services.episodic_memory import EpisodicMemoryStore

OWNER = "owner-1"
ENTITY = "ASH-A-00001"
SESSION = "session-1"

EVENT_DATA = {
    "risk_level": "medium",
    "summary": "The applicant has moderate repayment risk.",
    "key_risks": ["Existing debt obligations"],
    "mitigants": ["Stable operating history"],
    "missing_information": ["Updated bank statement"],
}


@pytest.fixture
def store(tmp_path):
    return EpisodicMemoryStore(tmp_path / "memory.sqlite3")


def append(store, **overrides):
    values = {
        "owner_id": OWNER,
        "entity_id": ENTITY,
        "session_id": SESSION,
        "event_type": "underwriting_analysis_completed",
        "event_data": EVENT_DATA,
    }
    values.update(overrides)
    return store.append_event(**values)


def test_persists_events_after_store_recreation(tmp_path):
    database = tmp_path / "memory.sqlite3"

    first_store = EpisodicMemoryStore(database)
    created = append(first_store)

    restarted_store = EpisodicMemoryStore(database)
    events = restarted_store.get_recent_events(
        owner_id=OWNER,
        entity_id=ENTITY,
    )

    assert len(events) == 1
    assert events[0].event_id == created.event_id
    assert events[0].session_id == SESSION
    assert events[0].event_type == "underwriting_analysis_completed"
    assert events[0].event_data == EVENT_DATA
    assert events[0].occurred_at


def test_retrieves_events_across_sessions(store):
    append(store, session_id="session-1")
    append(store, session_id="session-2")

    events = store.get_recent_events(
        owner_id=OWNER,
        entity_id=ENTITY,
        exclude_session_id="session-3",
    )

    assert {event.session_id for event in events} == {
        "session-1",
        "session-2",
    }


def test_excludes_current_session(store):
    append(store, session_id="session-1")
    append(store, session_id="session-2")

    events = store.get_recent_events(
        owner_id=OWNER,
        entity_id=ENTITY,
        exclude_session_id="session-2",
    )

    assert [event.session_id for event in events] == ["session-1"]


def test_isolates_applicants(store):
    append(store, entity_id="ASH-A-00001")
    append(store, entity_id="ASH-A-00002")

    events = store.get_recent_events(
        owner_id=OWNER,
        entity_id="ASH-A-00001",
    )

    assert len(events) == 1
    assert events[0].entity_id == "ASH-A-00001"


def test_isolates_owners(store):
    append(store, owner_id="owner-1")
    append(store, owner_id="owner-2")

    events = store.get_recent_events(
        owner_id="owner-1",
        entity_id=ENTITY,
    )

    assert len(events) == 1
    assert events[0].owner_id == "owner-1"


def test_returns_events_in_chronological_order(store):
    first = append(store, session_id="session-1")
    second = append(store, session_id="session-2")

    events = store.get_recent_events(
        owner_id=OWNER,
        entity_id=ENTITY,
    )

    assert [event.event_id for event in events] == [
        first.event_id,
        second.event_id,
    ]


def test_respects_event_limit(store):
    for index in range(4):
        append(store, session_id=f"session-{index}")

    events = store.get_recent_events(
        owner_id=OWNER,
        entity_id=ENTITY,
        limit=2,
    )

    assert len(events) == 2
    assert [event.session_id for event in events] == [
        "session-2",
        "session-3",
    ]


def test_rejects_invalid_event_type(store):
    with pytest.raises(ValueError, match="event type"):
        append(store, event_type="applicant_updated")


def test_rejects_unapproved_event_fields(store):
    invalid_data = {
        **EVENT_DATA,
        "annual_revenue_inr": "1000000",
    }

    with pytest.raises(ValueError, match="exactly"):
        append(store, event_data=invalid_data)


def test_rejects_invalid_risk_level(store):
    invalid_data = {
        **EVENT_DATA,
        "risk_level": "approved",
    }

    with pytest.raises(ValueError, match="risk_level"):
        append(store, event_data=invalid_data)


def test_rejects_empty_scope(store):
    with pytest.raises(ValueError, match="owner_id"):
        store.get_recent_events(
            owner_id=" ",
            entity_id=ENTITY,
        )

    with pytest.raises(ValueError, match="entity_id"):
        store.get_recent_events(
            owner_id=OWNER,
            entity_id=" ",
        )

    with pytest.raises(ValueError, match="session_id"):
        append(store, session_id=" ")


def test_rejects_invalid_limit(store):
    with pytest.raises(ValueError, match="limit"):
        store.get_recent_events(
            owner_id=OWNER,
            entity_id=ENTITY,
            limit=0,
        )


def test_persists_revised_underwriting_event(store):
    event = append(
        store,
        event_type="underwriting_analysis_revised",
    )

    assert event.event_type == "underwriting_analysis_revised"
    assert event.event_data == EVENT_DATA

    events = store.get_recent_events(
        owner_id=OWNER,
        entity_id=ENTITY,
    )

    assert len(events) == 1
    assert events[0].event_type == "underwriting_analysis_revised"
