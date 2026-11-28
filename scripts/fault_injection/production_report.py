from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.fault_injection.production_runner import run_all_scenarios


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run production-backed Wealth Pilot reliability fault scenarios."
    )
    parser.add_argument(
        "--output",
        default="reports/m7/fault-injection-production.json",
        help="Path for the JSON evidence report.",
    )
    args = parser.parse_args()

    report = run_all_scenarios()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Production-backed fault-injection report: {output}")
    print("Provider calls are mocked; latency is not measured.")
    for scenario in report["scenarios"]:
        baseline = scenario["baseline"]
        hardened = scenario["hardened"]
        print(scenario["scenario"])
        print(
            f"  baseline: success={baseline['success_rate']:.0%}, "
            f"provider_calls={baseline['provider_calls']}"
        )
        print(
            f"  hardened: success={hardened['success_rate']:.0%}, "
            f"provider_calls={hardened['provider_calls']}, "
            f"retries={hardened['retries']}, "
            f"breaker_rejections={hardened['circuit_breaker_rejections']}, "
            f"state={hardened['final_circuit_state']}"
        )


if __name__ == "__main__":
    main()
