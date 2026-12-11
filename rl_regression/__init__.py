"""Compare simulation policies on matching scenarios and episode seeds."""

from dataclasses import dataclass
from math import isfinite
from typing import Iterable, Mapping

EpisodeKey = tuple[str, int]
Scores = Mapping[EpisodeKey, Mapping[str, float]]


@dataclass(frozen=True)
class Rule:
    metric: str
    direction: str
    tolerance: float = 0.0

    def __post_init__(self):
        if self.direction not in {"higher", "lower"}:
            raise ValueError("direction must be higher or lower")
        if not isfinite(self.tolerance) or self.tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative")


@dataclass(frozen=True)
class Check:
    scenario: str
    seed: int
    metric: str
    baseline: float
    candidate: float
    passed: bool


def compare(baseline: Scores, candidate: Scores, rules: Iterable[Rule]) -> list[Check]:
    """Check the largest allowed absolute deterioration for each matched episode."""
    rules = tuple(rules)
    if not baseline or not rules:
        raise ValueError("provide at least one episode and one rule")
    missing = baseline.keys() - candidate.keys()
    extra = candidate.keys() - baseline.keys()
    if missing or extra:
        raise ValueError(f"episode sets differ: missing={sorted(missing)}, extra={sorted(extra)}")

    checks = []
    for scenario, seed in sorted(baseline):
        key = (scenario, seed)
        for rule in rules:
            try:
                before = baseline[key][rule.metric]
                after = candidate[key][rule.metric]
            except KeyError as exc:
                raise ValueError(f"{key}: missing metric {rule.metric}") from exc
            if not all(isfinite(value) for value in (before, after)):
                raise ValueError(f"{key}: nonfinite metric {rule.metric}")
            deterioration = before - after if rule.direction == "higher" else after - before
            checks.append(
                Check(scenario, seed, rule.metric, before, after, deterioration <= rule.tolerance)
            )
    return checks
