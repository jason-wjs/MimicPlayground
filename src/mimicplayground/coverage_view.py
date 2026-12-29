"""Check observed subset work against a public history of nominal failure bounds."""

import math

from .evaluate import SIZES
from .score import STAGES

SUBSETS = ("quick", "dev", "screen", "witness", "tail")


def _positive(n):
    if type(n) is not int or n < 1:
        raise ValueError("Expected a positive count of subset observations")
    return n


def costs(stages, trace, levels, spec):
    """Checks with overlapping failures consume work but cannot claim unique exclusions."""
    if not isinstance(stages, dict) or "dev" not in stages or set(stages) - set(SUBSETS):
        raise ValueError("Unknown subset or missing final development replay")
    limits = {
        key: sum(
            not r["full_nominal"]
            and (mark["observed_s"] is None or r["seconds"] < mark["observed_s"])
            and r["failure_floor"] > mark["allowed_failures"]
            for r in trace
        )
        for key, mark in levels.items()
    }
    result = {}
    for stage in SUBSETS:
        if stage not in stages:
            continue
        row = stages[stage]
        count = _positive(row["saves"])
        trials = _positive(row.get("replays", count))
        clips = _positive(row["clip_replays"])
        seconds = row["replay_s"]
        steps = _positive(row["steps"])
        lo, hi = _positive(row["min_workers"]), _positive(row["max_workers"])
        size = SIZES.get(stage)
        if (
            count > len(trace)
            or trials < count
            or trials != count
            and stage != "witness"
            or type(seconds) not in (int, float)
            or not math.isfinite(seconds)
            or seconds <= 0
            or lo > hi
            or steps < clips
            or size
            and clips != trials * size * len(STAGES[stage][1])
            or not size
            and not trials <= clips <= trials * (SIZES["screen"] if stage == "witness" else spec.clips)
        ):
            raise ValueError("Inconsistent subset counts or timings")
        exclusive = row["unique_exclusions"]
        if not isinstance(exclusive, dict) or exclusive.keys() != levels.keys():
            raise ValueError("Mismatched coverage targets")
        for key, n in exclusive.items():
            if type(n) is not int or not 0 <= n <= min(count, limits[key]):
                raise ValueError("Subset exclusions exceed the evidence available for this target")
            limits[key] -= n
        result[stage] = {
            "saves": count,
            "replays": trials,
            "clip_replays": clips,
            "steps": steps,
            "replay_s": seconds,
            "min_workers": lo,
            "max_workers": hi,
            "unique_exclusions": exclusive,
        }
    return result
