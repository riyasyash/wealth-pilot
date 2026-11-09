import json
from pathlib import Path
from datetime import datetime, timezone


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = PROJECT_ROOT / "reports" / "m1"


def save_report(data: dict, filename: str) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    path = REPORT_DIR / filename

    path.write_text(
        json.dumps(data, indent=2, default=str),
        encoding="utf-8",
    )

    print(f"\nReport saved: {path.relative_to(PROJECT_ROOT)}")
    return path