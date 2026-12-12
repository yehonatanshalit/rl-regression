import pytest

from rl_regression import Rule, compare


def test_higher_metric_regression_beyond_tolerance_fails():
    baseline = {("push", 42): {"recovery_score": 0.9}}
    candidate = {("push", 42): {"recovery_score": 0.7}}
    (check,) = compare(baseline, candidate, [Rule("recovery_score", "higher", 0.05)])
    assert not check.passed
    assert (check.scenario, check.seed, check.baseline, check.candidate) == ("push", 42, 0.9, 0.7)


def test_drop_within_tolerance_passes():
    (check,) = compare({("push", 1): {"m": 0.9}}, {("push", 1): {"m": 0.86}}, [Rule("m", "higher", 0.05)])
    assert check.passed


def test_lower_is_better_metrics_fail_when_they_rise():
    (check,) = compare({("walk", 1): {"energy": 10.0}}, {("walk", 1): {"energy": 12.0}}, [Rule("energy", "lower", 1.0)])
    assert not check.passed


def test_improvements_always_pass():
    checks = compare(
        {("walk", 1): {"score": 0.5, "energy": 10.0}},
        {("walk", 1): {"score": 0.9, "energy": 5.0}},
        [Rule("score", "higher"), Rule("energy", "lower")],
    )
    assert all(check.passed for check in checks)


def test_one_check_per_episode_and_rule_in_sorted_order():
    scores = {("b", 2): {"m": 1.0}, ("a", 1): {"m": 1.0}, ("a", 0): {"m": 1.0}}
    checks = compare(scores, scores, [Rule("m", "higher"), Rule("m", "lower")])
    assert [(c.scenario, c.seed) for c in checks] == [("a", 0), ("a", 0), ("a", 1), ("a", 1), ("b", 2), ("b", 2)]


def test_episode_sets_must_match():
    with pytest.raises(ValueError, match="episode sets differ"):
        compare({("a", 1): {"m": 1.0}}, {("a", 2): {"m": 1.0}}, [Rule("m", "higher")])


def test_missing_metric_is_reported():
    with pytest.raises(ValueError, match="missing metric m"):
        compare({("a", 1): {"m": 1.0}}, {("a", 1): {"other": 1.0}}, [Rule("m", "higher")])


def test_nonfinite_metric_is_rejected():
    with pytest.raises(ValueError, match="nonfinite"):
        compare({("a", 1): {"m": float("nan")}}, {("a", 1): {"m": 1.0}}, [Rule("m", "higher")])


def test_empty_inputs_are_rejected():
    with pytest.raises(ValueError, match="at least one"):
        compare({}, {}, [Rule("m", "higher")])
    with pytest.raises(ValueError, match="at least one"):
        compare({("a", 1): {"m": 1.0}}, {("a", 1): {"m": 1.0}}, [])


@pytest.mark.parametrize(
    "direction, tolerance",
    [("up", 0.0), ("higher", -0.1), ("lower", float("inf")), ("lower", float("nan"))],
)
def test_invalid_rules_are_rejected(direction, tolerance):
    with pytest.raises(ValueError):
        Rule("m", direction, tolerance)
