import pytest

from app.services.semantic_memory import SemanticMemoryStore

OWNER = "owner-1"
ENTITY = "ASH-A-00001"


@pytest.fixture
def store(tmp_path):
    return SemanticMemoryStore(tmp_path / "memory.sqlite3")


def remember(store, **overrides):
    values = {
        "owner_id": OWNER,
        "entity_id": ENTITY,
        "fact_key": "business_sector",
        "fact_value": "textile",
        "fact_type": "business_profile",
        "source": "user_statement",
    }
    values.update(overrides)
    return store.upsert_fact(**values)


def test_persists_facts_after_store_recreation(tmp_path):
    database = tmp_path / "memory.sqlite3"

    first = SemanticMemoryStore(database)
    created = remember(first)

    restarted = SemanticMemoryStore(database)
    facts = restarted.get_facts(owner_id=OWNER, entity_id=ENTITY)

    assert len(facts) == 1
    assert facts[0].fact_id == created.fact_id
    assert facts[0].fact_key == "business_sector"
    assert facts[0].fact_value == "textile"


def test_updates_existing_fact_instead_of_creating_duplicate(store):
    remember(store, fact_value="textile")

    updated = remember(
        store,
        fact_value="automotive components",
        source="human_confirmation",
    )

    facts = store.get_facts(owner_id=OWNER, entity_id=ENTITY)

    assert len(facts) == 1
    assert facts[0].fact_id == updated.fact_id
    assert facts[0].fact_value == "automotive components"
    assert facts[0].source == "human_confirmation"


def test_isolates_facts_by_owner(store):
    remember(store, owner_id="owner-1")
    remember(store, owner_id="owner-2")

    facts = store.get_facts(owner_id="owner-1", entity_id=ENTITY)

    assert len(facts) == 1
    assert facts[0].owner_id == "owner-1"


def test_isolates_facts_by_applicant(store):
    remember(store, entity_id="ASH-A-00001")
    remember(store, entity_id="ASH-A-00002")

    facts = store.get_facts(owner_id=OWNER, entity_id="ASH-A-00001")

    assert len(facts) == 1
    assert facts[0].entity_id == "ASH-A-00001"


def test_deactivates_fact(store):
    remember(store)

    assert store.deactivate_fact(
        owner_id=OWNER,
        entity_id=ENTITY,
        fact_key="business_sector",
    )

    assert store.get_facts(owner_id=OWNER, entity_id=ENTITY) == []


def test_rejects_unsupported_fact_key(store):
    with pytest.raises(ValueError, match="fact key"):
        remember(store, fact_key="applicant_name")


def test_rejects_invalid_source(store):
    with pytest.raises(ValueError, match="source"):
        remember(store, source="model_guess")


def test_rejects_empty_scope(store):
    with pytest.raises(ValueError, match="owner_id"):
        remember(store, owner_id=" ")


def test_rejects_empty_fact_value(store):
    with pytest.raises(ValueError, match="fact_value"):
        remember(store, fact_value=" ")
