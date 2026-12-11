"""Adapter for AI Humanoid's sampled frame traces."""

import json
from collections import defaultdict
from math import hypot, isfinite
from pathlib import Path
from statistics import fmean

from . import EpisodeKey


def load_humanoid(path: str | Path) -> dict[EpisodeKey, dict[str, float]]:
    """Read a JSONL trace and compute episode-level sampled metrics."""
    samples = defaultdict(list)
    episodes = {}
    last_time = {}
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                frame = json.loads(line)
                if frame["type"] == "metadata":
                    continue
                if frame["type"] != "frame":
                    raise ValueError("expected a metadata or frame record")
                scenario, seed = frame["scenario"], frame["episode_seed"]
                if not isinstance(scenario, str) or type(seed) is not int:
                    raise ValueError("expected a scenario string and integer episode_seed")
                key = (scenario, seed)
                episode, time = frame["episode"], frame["time_s"]
                if key in episodes and episodes[key] != episode:
                    raise ValueError(f"duplicate episode key {key}")
                if not isfinite(time) or time <= last_time.get(key, float("-inf")):
                    raise ValueError(f"non-increasing or invalid timestamp for {key}")
                _, _, height = frame["base_position_m"]
                x, y, _, _ = frame["base_quaternion_xyzw"]
                angular_speed = hypot(*frame["base_angular_velocity_rad_s"])
                if not all(isfinite(value) for value in (height, x, y, angular_speed)):
                    raise ValueError("nonfinite pose or velocity")
                left, right = frame["foot_contact_count"]
                episodes[key], last_time[key] = episode, time
                samples[key].append(
                    (height > 0.9 and 1 - 2 * (x*x + y*y) > 0.85,
                     left > 0 and right > 0, angular_speed)
                )
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if not samples:
        raise ValueError(f"{path}: no frames")
    return {
        key: {
            "standing_sample_fraction": fmean(frame[0] for frame in frames),
            "both_feet_contact_fraction": fmean(frame[1] for frame in frames),
            "mean_angular_speed_rad_s": fmean(frame[2] for frame in frames),
        }
        for key, frames in samples.items()
    }
