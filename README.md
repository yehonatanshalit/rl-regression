# RL Regression

[![CI](https://github.com/yehonatanshalit/rl-regression/actions/workflows/ci.yml/badge.svg)](https://github.com/yehonatanshalit/rl-regression/actions/workflows/ci.yml)

Compare policy evaluations on the same simulation scenarios and episode seeds.
The Python API accepts episode metrics from any simulator. The first adapter reads
AI Humanoid frame traces without importing its simulator or loading weights.

Requires Python 3.10 or newer. No runtime dependencies.

```sh
python -m pip install .
rl-regression baseline.jsonl candidate.jsonl --rule standing_sample_fraction:higher:0.05
```

The CLI emits JSON with a record for each episode and rule. Exit status 0 means
all checks passed, 1 indicates a regression, and 2 indicates an invalid input.
Both traces must contain exactly the same scenario and seed pairs. Generate
them using matching initial conditions, sampling intervals and episode horizons.

```python
from rl_regression import Rule, compare

baseline = {("push", 42): {"recovery_score": 0.9}}
candidate = {("push", 42): {"recovery_score": 0.7}}
checks = compare(baseline, candidate, [Rule("recovery_score", "higher", 0.05)])
assert not checks[0].passed
```

Tolerance is an absolute difference in metric units, applied per episode.
The Humanoid adapter reports standing sample fraction, both-feet contact
fraction, and mean angular speed in rad/s. Fractions describe recorded
samples and do not estimate unsampled time, penalize early termination, or
measure sustained recovery.

## Development

```sh
python -m pip install -e ".[test]"
pytest
```
