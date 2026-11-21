from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from scripts.fault_injection.runner import run_all_scenarios


def build_report() -> dict[str, Any]:
    report = run_all_scenarios()

    for scenario in report["scenarios"]:
        baseline = scenario["baseline"]
        hardened = scenario["hardened"]

        scenario["comparison"] = {
            "success_rate_delta": round(
                hardened["success_rate"] - baseline["success_rate"], 4
            ),
            "error_rate_delta": round(
                hardened["error_rate"] - baseline["error_rate"], 4
            ),
            "provider_attempts_delta": (
                hardened["provider_attempts"] - baseline["provider_attempts"]
            ),
            "retry_count_delta": (hardened["retries"] - baseline["retries"]),
            "circuit_breaker_rejections": (hardened["circuit_breaker_rejections"]),
        }

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Wealth Pilot reliability fault-injection scenarios."
    )
    parser.add_argument(
        "--output",
        default="reports/m7/fault-injection.json",
        help="Path for the JSON report.",
    )
    args = parser.parse_args()

    report = build_report()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Fault-injection report written to: {output_path}")
    print()

    for scenario in report["scenarios"]:
        baseline = scenario["baseline"]
        hardened = scenario["hardened"]

        print(scenario["scenario"])
        print(
            f"  Baseline:  success={baseline['success_rate']:.0%}, "
            f"attempts={baseline['provider_attempts']}, "
            f"errors={baseline['failures']}"
        )
        print(
            f"  Hardened:  success={hardened['success_rate']:.0%}, "
            f"attempts={hardened['provider_attempts']}, "
            f"errors={hardened['failures']}, "
            f"breaker_rejections="
            f"{hardened['circuit_breaker_rejections']}"
        )
        print()


if __name__ == "__main__":
    main()
