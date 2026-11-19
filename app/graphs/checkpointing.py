from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from langgraph.checkpoint.sqlite import SqliteSaver

from app.domain.policy_models import PolicyBundle
from app.graphs.underwriting import build_underwriting_graph


@contextmanager
def open_underwriting_graph(
    *,
    intake_agent,
    document_rag,
    underwriting_session,
    policies: PolicyBundle,
    checkpoint_db_path: str | Path,
) -> Iterator:
    """
    Create a persistent underwriting graph backed by SQLite.

    Keep this context open for the lifetime of the graph. Closing it
    releases the SQLite connection; a later instance can reopen the
    same database and recover existing graph state.
    """

    database_path = Path(checkpoint_db_path)
    database_path.parent.mkdir(parents=True, exist_ok=True)

    with SqliteSaver.from_conn_string(str(database_path)) as checkpointer:
        checkpointer.setup()

        graph = build_underwriting_graph(
            intake_agent=intake_agent,
            document_rag=document_rag,
            underwriting_session=underwriting_session,
            policies=policies,
            checkpointer=checkpointer,
        )

        yield graph