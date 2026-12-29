"""Describe native Sparse5 references by completion across all robots, seeds and durations."""

import argparse
import hashlib
import json
from itertools import pairwise
from pathlib import Path
from statistics import median

import numpy as np

from . import paired_results
from .evaluate import save
from .paired_replay import successful
from .robots import ROBOTS


def features(kp):
    """Use native 50 Hz intervals and six tracked positions in world coordinates."""
    xyz = kp[:, :, :3].astype(np.float64)
    speed = np.linalg.norm(50 * np.diff(xyz, axis=0), axis=2)
    # Ankle body origins sit above the ground. This measures a separation, not floor height.
    height = xyz[:, 0, 2] - np.min(xyz[:, -2:, 2], axis=1)
    return {
        "duration_s": (len(xyz) - 1) / 50,
        "initial_height_m": float(height[0]),
        "min_height_m": float(height.min()),
        "drop_m": float(height[0] - height.min()),
        "initial_peak_speed_mps": float(np.max(speed[0])),
        "speed_p99_mps": float(np.quantile(speed, 0.99)),
    }


def _group(clips, refs):
    incomplete = [step for _, outcomes in clips for step in outcomes if not successful(step)]
    fractions = [r["completed_steps"] / r["total_steps"] for r in incomplete]
    return {
        "clips": len(clips),
        "incomplete": {
            "count": len(incomplete),
            "numerical_stops": sum("numerical_stop" in r for r in incomplete),
            "within_first_second": sum(r["completed_steps"] < 50 for r in incomplete),
            "median_fraction": median(fractions) if incomplete else None,
        },
        "native_medians": {
            robot: {k: median(records[i][k] for i, _ in clips) for k in records[0]} if clips else None
            for robot, records in refs.items()
        },
    }


def report(work, runs, cohort):
    evidence = cohort.read_bytes()
    verified, traces, goals = paired_results.verified_cohort(work, None, runs)
    if verified != json.loads(evidence):
        raise ValueError("Inconsistent Paired cohort")
    seeds = sorted({r["seed"] for r in verified["runs"]})
    if len(seeds) < 2:
        raise ValueError("Need at least two independent training seeds")
    refs = {}
    for r in ROBOTS:
        stamp, _, offsets, kp = paired_results.load(work / f"{r.alias}-goals", r)
        if stamp != goals[r.alias][0]:
            raise ValueError("Reference changed during the difficulty audit")
        refs[r.alias] = [features(kp[a:b]) for a, b in pairwise(offsets)]
    groups = {"all": [], "none": [], "mixed": []}
    for i, outcomes in enumerate(zip(*traces.values(), strict=True)):
        n = sum(map(successful, outcomes))
        groups["all" if n == len(outcomes) else "none" if n == 0 else "mixed"].append((i, outcomes))
    return {
        "schema": "paired-difficulty-v1",
        "diagnostic_only": True,
        "source_sha256": verified["source_sha256"],
        "cohort_sha256": hashlib.sha256(evidence).hexdigest(),
        "seeds": seeds,
        "replays_per_clip": len(traces),
        "groups": {key: _group(clips, refs) for key, clips in groups.items()},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--run", type=Path, nargs=2, action="append", required=True, metavar=("TRAIN", "REPLAY"))
    p.add_argument("--cohort", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    data = report(a.work, a.run, a.cohort)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    save(a.out, data)
    print(json.dumps({k: g["clips"] for k, g in data["groups"].items()}))


if __name__ == "__main__":
    main()
