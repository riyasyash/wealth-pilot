"""Pause -> kill -> restart -> resume evidence for the workflow and committee graphs.

Each step runs in a separate OS process against a shared SQLite checkpoint
database, so no in-memory state survives between pause and resume.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKERS = {
    "underwriting_graph": "tests/helpers/checkpoint_process_worker.py",
    "committee_graph": "tests/helpers/committee_checkpoint_process_worker.py",
}
OUTPUT = PROJECT_ROOT / "reports" / "m5" / "restart-resume-test.json"


def run_worker(worker: str, *args: str) -> dict:
    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / worker), *args],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def run_case(worker: str, decision: str) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        db = str(Path(tmp) / "checkpoints.sqlite")
        thread = f"restart-test-{decision}"
        paused = run_worker(worker, "start", db, thread)  # process A exits
        resumed = run_worker(worker, "resume", db, thread, decision)  # process B
    return {
        "decision": decision,
        "decision_recorded_exactly_once": resumed["audit_event_types"].count(
            "human_review_decision_recorded"
        )
        == 1,
        "paused_before_restart": paused["paused"],
        "pending_node": paused["next"],
        "resumed_in_new_process": resumed["terminal_status"],
        "audit_event_types": resumed["audit_event_types"],
        "graph_finished": resumed["next"] == [],
        "intake_calls_after_restart": resumed.get("intake_calls"),
    }


def run_low_risk_case() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        db = str(Path(tmp) / "checkpoints.sqlite")
        out = run_worker(
            WORKERS["underwriting_graph"], "start_low_risk", db, "restart-test-low"
        )
    return {
        "paused": out["paused"],
        "terminal_status": out["terminal_status"],
        "did_not_pause": not out["paused"],
    }


def main() -> None:
    report = {
        name: [run_case(worker, d) for d in ("approve", "reject")]
        for name, worker in WORKERS.items()
    }
    report["low_risk_no_pause"] = run_low_risk_case()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
