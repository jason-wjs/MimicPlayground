"""Check observed subset work against a public history of nominal failure bounds."""

import math

from .catalog import BONES
from .evaluate import SIZES
from .score import STAGES

SUBSETS = ("quick", "dev", "screen", "witness", "early_stop", "first_failure", "tail")


def miss_counts(size, failed, draw):
    """Return an exact ratio for missing every failure in a uniform draw without replacement."""
    if (
        any(type(n) is not int for n in (size, failed, draw))
        or not 0 <= failed <= size
        or not 1 <= draw <= size
    ):
        raise ValueError("Expected a valid library size, failure count and sample size")
    # A random sample and a fixed failure set are disjoint with the same probability
    # as a fixed sample and a random failure set. Choose the smaller combination.
    small, large = sorted((failed, draw))
    return math.comb(size - large, small), math.comb(size, small)


def draw_95(size, failed):
    """Smallest draw that intersects the known failures at least 95% of the time."""
    lo, hi = 0, 1
    while True:
        missed, total = miss_counts(size, failed, hi)
        if failed == 0:
            return None
        if 20 * missed <= total:
            break
        lo, hi = hi, min(2 * hi, size)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        missed, total = miss_counts(size, failed, mid)
        if 20 * missed <= total:
            hi = mid
        else:
            lo = mid
    return hi


def sampling(row, spec):
    """A measured count for the final policy is required, even for a hypothetical draw."""
    full = row.get("matched_full")
    if full:
        if full["count"] != spec.clips:
            raise ValueError("Different library size in the matched replay")
        counts = {p: full[p]["failed"] for p in row["profiles"]}
    elif (trace := row.get("nominal_trace")) and trace[-1]["full_nominal"]:
        counts = {"nominal": trace[-1]["failure_floor"]}
    else:
        return {}
    result = {}
    for profile, failed in counts.items():
        if not 0 <= failed - row["profiles"][profile]["failed"] <= spec.clips - SIZES["dev"]:
            raise ValueError("Full replay failure count contradicts development observations")
        p = {}
        for stage in ("quick", "dev", "screen"):
            n = SIZES[stage]
            missed, total = miss_counts(spec.clips, failed, n)
            p[str(n)] = (total - missed) / total
        result[profile] = {
            "count": spec.clips,
            "failed": failed,
            "draw_95": draw_95(spec.clips, failed),
            "probability": p,
        }
    return {"sampling": result}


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
        if stage == "early_stop" and spec != BONES:
            raise ValueError("Legacy early stops require BONES replays")
        if stage in ("first_failure", "early_stop") and clips > trials * (spec.clips - 1):
            raise ValueError("Expected incomplete first-failure prefixes")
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
            if stage in ("early_stop", "first_failure") and key != "100" and n:
                raise ValueError("An early stop can only exclude a perfect score")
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
