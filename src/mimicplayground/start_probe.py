"""Diagnostic of early failures on source-paired starts. No speedrun or ranking evidence."""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import adapter, full
from .boards import evidence
from .compare import RULES, read, replay
from .data import sha
from .diagnostics import ledger
from .evaluate import evaluate, save
from .nominations import candidates, selection_digest
from .replay_queue import await_memory, verified_selections
from .score import verified_policy

FRAMES = 110
HORIZONS = (25, 50, 100)
SLOW_MPS = 0.05
METHODS = ("mimicnow", "partymimic", "xmimic")
SCHEMA = "full-start-height-v1"


def start_bands(motions, starts):
    """Use the same vectorized float32 comparisons for pairs and the full population."""
    if starts.shape != (len(motions), 76) or not np.isfinite(starts).all():
        raise ValueError("Invalid starting states")
    speed = np.linalg.norm(starts[:, 12:15], axis=1)
    low = starts[:, 2] < 0.55
    high = (starts[:, 2] >= 0.75) & (starts[:, 2] <= 0.85)
    return speed, low, high


def pair_ids(motions, starts, excluded):
    """Use each recording once. Keep the closest pair in root speed with a strict time gap."""
    speed, low, high = start_bands(motions, starts)
    drop = {motions[i].get("source_sha256") for i in excluded}
    groups = defaultdict(lambda: ([], []))
    for i in np.flatnonzero((speed <= SLOW_MPS) & (low | high)).tolist():
        c = motions[i]
        if c.get("subset") != "motion_decode" or c["resampled_frames"] < FRAMES:
            continue
        key = c["source_sha256"]
        if key not in drop:
            groups[key][int(high[i])].append(i)

    def separate(i, j):
        x, y = motions[i]["source_interval"]
        u, v = motions[j]["source_interval"]
        return y < u or v < x

    pairs = []
    for left, right in groups.values():
        choices = ((abs(speed[i] - speed[j]), i, j) for i in left for j in right if separate(i, j))
        best = min(choices, default=None)
        if best is not None:
            pairs.append(best[1:])
    return sorted(pairs)


def outcomes(times, horizon):
    """Times are the first failed step, with FRAMES as a sentinel for survivors."""
    low, ref = (times <= horizon).T
    return {
        "low_only": int((low & ~ref).sum()),
        "reference_only": int((~low & ref).sum()),
        "both": int((low & ref).sum()),
        "neither": int((~low & ~ref).sum()),
    }


def consistency(trials):
    if set(trials) != {1, 2, 3}:
        raise ValueError("Expected comparison seeds 1, 2 and 3")
    times = np.stack(list(trials.values()))
    if times.ndim != 3 or times.shape[2] != 2 or not 1 <= times.min() <= times.max() <= FRAMES:
        raise ValueError("Invalid paired failure steps")
    result = {}
    for horizon in HORIZONS:
        low, ref = np.moveaxis(times <= horizon, -1, 0)
        result[str(horizon)] = {
            "low": int(low.all(0).sum()),
            "reference": int(ref.all(0).sum()),
            "low_only": int((low & ~ref).all(0).sum()),
            "reference_only": int((~low & ref).all(0).sum()),
        }
    return result


def prefixes(pairs, bounds):
    ids = [i for pair in pairs for i in pair]
    if not ids or len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= len(bounds):
        raise ValueError("Expected distinct low and reference start IDs")
    clipped = []
    for i in ids:
        j, start, end, initial = bounds[i]
        if j != i or end - start < FRAMES:
            raise ValueError("Missing lookahead or unexpected source order")
        clipped.append((i, start, start + FRAMES, initial))
    return clipped


def failure_steps(pairs, rows):
    if set(rows) != {i for pair in pairs for i in pair}:
        raise ValueError("Incomplete paired replay")
    times = []
    for pair in pairs:
        for i in pair:
            r = rows[i]["nominal"]
            n = r["steps"]
            if (
                type(r["failed"]) is not bool
                or type(n) is not int
                or not 1 <= n < FRAMES
                or (not r["failed"] and n != FRAMES - 1)
                or r["progress"] != n / (FRAMES - 1)
            ):
                raise ValueError("Inconsistent paired replay duration or termination")
            times.append(n if r["failed"] else FRAMES)
    return np.array(times).reshape(-1, 2)


def prepare(store, xml, exclude):
    select = verified_selections()
    identity, bounds = select(store, "full", False)
    if identity["scope"] != full.SCOPE or identity["protocol"] != full.PROTOCOL:
        raise ValueError("Expected a verified Full-323K store")
    nomination, discovery = candidates(store, exclude, xml, select, None)
    motions = read(store / "library.json")["motions"]
    frames = np.load(store / "states.npy", mmap_mode="r", allow_pickle=False)
    starts = frames[[b[1] for b in bounds]]
    pairs = pair_ids(motions, starts, {b[0] for b in discovery})
    clipped = prefixes(pairs, bounds)
    signature = identity | {
        "scope": "subset",
        "split": "paired-starts",
        "diagnostic_only": True,
        "study": SCHEMA,
        "frames_per_clip": FRAMES,
        "ids_sha256": selection_digest([b[0] for b in clipped]),
        "exclusions_sha256": nomination["nomination_sha256"],
    }
    return pairs, (signature, clipped)


def policies(runs, store, signature, xml, recipe):
    versions, ready = {}, {}
    with np.load(store / "evaluation.npz", allow_pickle=False) as fixture:
        dev_ids = set(fixture["ids"][:512].tolist())
    for run in runs:
        info = read(run / "run.json")
        key = info["method"], info["seed"]
        if (
            info["status"] != "completed"
            or info["scope"] != full.SCOPE
            or info["budget_s"] != RULES["budget_s"]
            or info["recipe"] != recipe
            or type(info["seed"]) is not int
            or key in ready
            or "H100" not in info["gpu"]
            or info.get("timing_eligible") is False
            or (run / "pilot.txt").exists()
        ):
            raise ValueError("Missing, duplicate or incompatible training run")
        adapter.identify(info, versions)
        savepoint = ledger(run, info["budget_s"])[-1]
        folder = run / "eval" / savepoint["file"]
        dev = evidence(folder, "dev", savepoint, info, expected_ids=dev_ids)
        fields = ("protocol", "revision", "fixture_sha256", "states", "index_sha256", "names_sha256", "init")
        if any(dev.get(k) != signature[k] for k in fields) or dev["xml_sha256"] != sha(xml):
            raise ValueError("Final checkpoint does not match the evaluation store or XML")
        ready[key] = (verified_policy(folder, savepoint, info), savepoint, dev["policy_sha256"])
    if set(ready) != {(m, s) for m in METHODS for s in RULES["formal_seeds"]}:
        raise ValueError("Require all three methods and three formal seeds")
    return ready


def guard():
    await_memory(8192, 90)


def study(args):
    await_memory(12288, 90)
    pairs, prepared = prepare(args.store, args.xml, args.exclude)
    print(f"Paired recordings {len(pairs)}", file=sys.stderr, flush=True)
    expected = prepared[0]
    ready = policies(args.runs, args.store, expected, args.xml, args.recipe)
    methods, runtime = {}, None
    for method in METHODS:
        trials, rows = {}, []
        for seed in RULES["formal_seeds"]:
            policy, ck, digest = ready[method, seed]
            dest = args.work / args.recipe / f"{method}-s{seed}"
            if not dest.exists():
                guard()
                evaluate(
                    policy,
                    args.xml,
                    dest,
                    args.store,
                    1,
                    expected["split"],
                    ("nominal",),
                    96,
                    prepared=prepared,
                    resume=True,
                    guard=guard,
                )
            summary, samples = replay(dest)
            if (
                any(summary.get(k) != v for k, v in expected.items())
                or summary["policy_sha256"] != digest
                or sha(policy) != digest
                or summary["check_sha256"] != sha(policy.with_suffix(".check.npz"))
                or summary["xml_sha256"] != sha(args.xml)
                or set(summary["profiles"]) != {"nominal"}
                or summary["workers"] != 1
                or summary["batch"] != min(96, 2 * len(pairs))
            ):
                raise ValueError("Incompatible paired-start outputs")
            version = {k: summary[k] for k in ("xml_sha256", "mujoco", "ort", "numpy", "implementation")}
            if runtime is not None and version != runtime:
                raise ValueError("Inconsistent paired-start simulator or runtime")
            runtime = version
            trials[seed] = failure_steps(pairs, samples)
            rows.append(
                {
                    "seed": seed,
                    "checkpoint_sha256": ck["sha256"],
                    "policy_sha256": digest,
                    "checkpoint_s": ck["seconds"],
                    "steps": {str(h): outcomes(trials[seed], h) for h in HORIZONS},
                }
            )
            print(method, seed, rows[-1]["steps"]["100"], file=sys.stderr, flush=True)
        methods[method] = {"trials": rows, "consistent": consistency(trials)}
    return {
        "schema": SCHEMA,
        "diagnostic_only": True,
        "protocol": full.PROTOCOL,
        "recipe": args.recipe,
        "pairs": len(pairs),
        "selection_sha256": expected["ids_sha256"],
        "control_hz": 50,
        "primary_step": 100,
        "profile": "nominal",
        "runtime": runtime,
        "methods": methods,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("store", "xml", "exclude", "work", "out"):
        p.add_argument("--" + flag, required=True, type=Path)
    p.add_argument("--recipe", choices=("official", "budget30"), default="official")
    p.add_argument("runs", type=Path, nargs="+")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    os.umask(0o077)
    args.work.mkdir(exist_ok=True, parents=True)
    result = study(args)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    save(args.out, result)
    print(json.dumps({"pairs": result["pairs"], "methods": len(result["methods"])}))


if __name__ == "__main__":
    main()
