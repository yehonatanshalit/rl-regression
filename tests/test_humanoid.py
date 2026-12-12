import json
import sys

import pytest

from rl_regression.__main__ import main
from rl_regression.humanoid import load_humanoid


def frame(time, *, height=1.0, quat=(0.0, 0.0, 0.0, 1.0), contacts=(1, 1), angular=(0.0, 0.0, 0.0),
          scenario="push", seed=7, episode=0):
    return {
        "type": "frame", "scenario": scenario, "episode_seed": seed, "episode": episode, "time_s": time,
        "base_position_m": [0.0, 0.0, height], "base_quaternion_xyzw": list(quat),
        "foot_contact_count": list(contacts), "base_angular_velocity_rad_s": list(angular),
    }


def write(path, records):
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


def test_metrics_are_fractions_of_sampled_frames(tmp_path):
    trace = write(tmp_path / "t.jsonl", [
        {"type": "metadata", "policy": "baseline"},
        frame(0.0),                                       # standing, both feet
        frame(0.1, height=0.4, contacts=(1, 0)),          # fallen, one foot
        frame(0.2, angular=(3.0, 4.0, 0.0)),              # standing, spinning at 5 rad/s
        frame(0.3, quat=(0.7, 0.0, 0.0, 0.714)),          # upright height but tipped over
    ])
    metrics = load_humanoid(trace)[("push", 7)]
    assert metrics["standing_sample_fraction"] == pytest.approx(0.5)
    assert metrics["both_feet_contact_fraction"] == pytest.approx(0.75)
    assert metrics["mean_angular_speed_rad_s"] == pytest.approx(1.25)


def test_episodes_are_keyed_by_scenario_and_seed(tmp_path):
    trace = write(tmp_path / "t.jsonl", [frame(0.0, seed=1, episode=0), frame(0.0, seed=2, episode=1)])
    assert set(load_humanoid(trace)) == {("push", 1), ("push", 2)}


def test_a_utf8_bom_is_accepted(tmp_path):
    path = tmp_path / "bom.jsonl"
    path.write_bytes(b"\xef\xbb\xbf" + json.dumps(frame(0.0)).encode() + b"\n")
    assert ("push", 7) in load_humanoid(path)


@pytest.mark.parametrize(
    "records, message",
    [
        ([frame(0.0), frame(0.0)], "non-increasing"),
        ([frame(0.0, episode=0), frame(0.1, episode=1)], "duplicate episode key"),
        ([{"type": "unknown"}], "expected a metadata or frame record"),
        ([frame(0.0, seed="7")], "integer episode_seed"),
        ([frame(0.0, height=float("nan"))], "nonfinite"),
        ([{"type": "metadata"}], "no frames"),
    ],
)
def test_invalid_traces_are_rejected_with_the_line_number(tmp_path, records, message):
    trace = write(tmp_path / "bad.jsonl", records)
    with pytest.raises(ValueError, match=message):
        load_humanoid(trace)


def run_cli(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["rl-regression", *args])
    code = main()
    return code, capsys.readouterr()


def test_cli_exit_codes(tmp_path, monkeypatch, capsys):
    good = write(tmp_path / "good.jsonl", [frame(0.0), frame(0.1)])
    worse = write(tmp_path / "worse.jsonl", [frame(0.0), frame(0.1, height=0.3)])
    rule = ["--rule", "standing_sample_fraction:higher:0.05"]

    code, out = run_cli(monkeypatch, capsys, str(good), str(good), *rule)
    assert code == 0 and json.loads(out.out)[0]["passed"] is True

    code, out = run_cli(monkeypatch, capsys, str(good), str(worse), *rule)
    assert code == 1 and json.loads(out.out)[0]["passed"] is False

    code, out = run_cli(monkeypatch, capsys, str(good), str(tmp_path / "missing.jsonl"), *rule)
    assert code == 2 and "rl-regression:" in out.err

    code, out = run_cli(monkeypatch, capsys, str(good), str(good), "--rule", "not-a-rule")
    assert code == 2
