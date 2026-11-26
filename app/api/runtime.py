from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

from app.core.config import LLMConfig
from app.core.llm import LLMClient
from app.bootstrap import open_committee_underwriting_graph
from app.policies.loader import load_policy_bundle
from app.services.financial_document_rag import FinancialDocumentRAG
from app.services.semantic_index import (
    SemanticIndexConfig,
    SemanticIndexStore,
)
from app.services.working_memory import (
    WorkingMemoryConfig,
    WorkingMemoryStore,
)


@contextmanager
def open_api_runtime():
    """
    Compose the production underwriting dependencies for the API.

    The MCP client and SQLite checkpointer remain alive for the
    lifetime of the application.
    """
    runtime_dir = Path(
        os.getenv(
            "WEALTHPILOT_RUNTIME_DIR",
            "data/wealthpilot/runtime",
        )
    )
    runtime_dir.mkdir(parents=True, exist_ok=True)

    qdrant_path = Path(
        os.getenv(
            "WEALTHPILOT_QDRANT_PATH",
            str(runtime_dir / "qdrant"),
        )
    )

    llm = LLMClient(LLMConfig.from_env())

    memory = WorkingMemoryStore(
        WorkingMemoryConfig(
            database_path=runtime_dir / "memory.sqlite3",
        )
    )

    store = SemanticIndexStore(
        SemanticIndexConfig(storage_path=qdrant_path),
    )

    try:
        if store.count() == 0:
            raise RuntimeError(
                "The policy index is empty. Run scripts.index_corpus first."
            )

        document_rag = FinancialDocumentRAG(
            llm=llm,
            store=store,
        )

        policies = load_policy_bundle()

        with open_committee_underwriting_graph(
            llm=llm,
            memory=memory,
            document_rag=document_rag,
            policies=policies,
            checkpoint_db_path=runtime_dir / "underwriting.sqlite3",
        ) as graph:
            yield graph

    finally:
        store.close()
