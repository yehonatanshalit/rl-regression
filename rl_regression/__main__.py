import argparse
import json
import sys
from dataclasses import asdict

from . import Rule, compare
from .humanoid import load_humanoid


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare AI Humanoid JSONL traces")
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument(
        "--rule", action="append", required=True, metavar="METRIC:DIRECTION:TOLERANCE"
    )
    args = parser.parse_args()
    try:
        rules = []
        for spec in args.rule:
            metric, direction, tolerance = spec.split(":")
            rules.append(Rule(metric, direction, float(tolerance)))
        checks = compare(load_humanoid(args.baseline), load_humanoid(args.candidate), rules)
    except (OSError, ValueError) as exc:
        print(f"rl-regression: {exc}", file=sys.stderr)
        return 2
    print(json.dumps([asdict(check) for check in checks], indent=2, allow_nan=False))
    return 0 if all(check.passed for check in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
