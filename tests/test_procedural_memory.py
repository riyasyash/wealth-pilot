import pytest

from app.services.procedural_memory import ProceduralMemoryStore

OWNER = "owner-1"
ENTITY = "ASH-A-00001"


@pytest.fixture
def store(tmp_path):
    return ProceduralMemoryStore(tmp_path / "memory.sqlite3")


def remember(store, **overrides):
    values = {
        "owner_id": OWNER,
        "entity_id": ENTITY,
        "procedure_key": "seasonality_validation",
        "task_type": "underwriting",
        "instruction": (
            "Compare reported seasonal periods against "
            "available bank-statement coverage."
        ),
        "source": "human_confirmation",
    }
    values.update(overrides)
    return store.upsert_procedure(**values)


def test_persists_procedure_after_store_recreation(tmp_path):
    database = tmp_path / "memory.sqlite3"

    first = ProceduralMemoryStore(database)
    created = remember(first)

    restarted = ProceduralMemoryStore(database)
    procedures = restarted.get_procedures(
        owner_id=OWNER,
        entity_id=ENTITY,
        task_type="underwriting",
    )

    assert len(procedures) == 1
    assert procedures[0].procedure_id == created.procedure_id
    assert procedures[0].instruction == created.instruction
    assert procedures[0].version == 1


def test_updates_existing_procedure_instead_of_creating_duplicate(store):
    remember(store)

    updated = remember(
        store,
        instruction=(
            "Compare reported seasonal periods against statement coverage "
            "and explicitly document any uncovered months."
        ),
    )

    procedures = store.get_procedures(
        owner_id=OWNER,
        entity_id=ENTITY,
        task_type="underwriting",
    )

    assert len(procedures) == 1
    assert procedures[0].procedure_id == updated.procedure_id
    assert procedures[0].version == 2
    assert "uncovered months" in procedures[0].instruction


def test_isolates_procedures_by_owner(store):
    remember(store, owner_id="owner-1")
    remember(store, owner_id="owner-2")

    procedures = store.get_procedures(
        owner_id="owner-1",
        entity_id=ENTITY,
        task_type="underwriting",
    )

    assert len(procedures) == 1
    assert procedures[0].owner_id == "owner-1"


def test_isolates_procedures_by_applicant(store):
    remember(store, entity_id="ASH-A-00001")
    remember(store, entity_id="ASH-A-00002")

    procedures = store.get_procedures(
        owner_id=OWNER,
        entity_id="ASH-A-00001",
        task_type="underwriting",
    )

    assert len(procedures) == 1
    assert procedures[0].entity_id == "ASH-A-00001"


def test_deactivates_procedure(store):
    remember(store)

    assert store.deactivate_procedure(
        owner_id=OWNER,
        entity_id=ENTITY,
        procedure_key="seasonality_validation",
    )

    assert (
        store.get_procedures(
            owner_id=OWNER,
            entity_id=ENTITY,
            task_type="underwriting",
        )
        == []
    )


def test_rejects_unsupported_procedure_key(store):
    with pytest.raises(ValueError, match="procedure key"):
        remember(store, procedure_key="arbitrary_instruction")


def test_rejects_untrusted_procedure_source(store):
    with pytest.raises(ValueError, match="source"):
        remember(store, source="user_statement")


def test_rejects_empty_instruction(store):
    with pytest.raises(ValueError, match="instruction"):
        remember(store, instruction="  ")


def test_rejects_empty_scope(store):
    with pytest.raises(ValueError, match="owner_id"):
        remember(store, owner_id=" ")
