from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from app.services.semantic_index import SemanticIndexConfig, SemanticIndexStore


def ensure_policy_index() -> None:
    qdrant_path = Path(
        os.getenv(
            "WEALTHPILOT_QDRANT_PATH",
            "data/wealthpilot/runtime/qdrant",
        )
    )
    config = SemanticIndexConfig(storage_path=qdrant_path)

    with SemanticIndexStore(config) as store:
        indexed_points = store.count()

    if indexed_points == 0:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.index_corpus",
                "--qdrant-path",
                str(qdrant_path),
            ],
            check=True,
        )


def main() -> None:
    ensure_policy_index()
    os.execvp(
        "uvicorn",
        [
            "uvicorn",
            "app.api.main:app",
            "--host",
            "0.0.0.0",
            "--port",
            os.getenv("PORT", "8000"),
        ],
    )


if __name__ == "__main__":
    main()
