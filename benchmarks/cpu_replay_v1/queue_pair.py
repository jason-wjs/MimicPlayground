"""Audit repeated two-worker BONES replays in both queue orders. Never extract private clips."""

import argparse
import math
from pathlib import Path

from mimicplayground.boards import checkpoint_ledger, replay_evidence
from mimicplayground.catalog import BONES
from mimicplayground.compare import read
from mimicplayground.data import sha
from mimicplayground.evaluate import save

SEEDS = (1, 2)
SAVE = "ckpt_002880.npz"


def windows(root, order):
    events = [
        line.split()
        for line in (root / "main.log").read_text().splitlines()
        if line.startswith(("START ", "DONE "))
    ]
    if [event[:2] for event in events] != [[e, str(n)] for n in order for e in ("START", "DONE")]:
        raise ValueError("Expected exactly two drains in the specified order")
    times = [float(t) for _, _, t in events]
    if any(not math.isfinite(t) for t in times) or not 0 < times[0] < times[1] < times[2] < times[3]:
        raise ValueError("Invalid queue intervals")
    return list(zip(order, times[::2], times[1::2], strict=True))


def timing(root, parallel, begin, end, drain, rows):
    """Use the union of scoring intervals so two concurrent jobs do not double-count time."""
    workers = 2 // parallel
    slots = {str(root / str(parallel) / f"s{s}"): s for s in SEEDS}
    if drain["counts"] != {"done": 2} or len(drain["jobs"]) != 2:
        raise ValueError("Both jobs must have completed")
    spans, seconds = [], {}
    for item in drain["jobs"]:
        job = item["job"]
        seed = slots.pop(job["run"], None)
        start, stop = item["started"], item["finished"]
        if (
            seed is None
            or job["stage"] != "dev"
            or job["select"] != [SAVE]
            or job["batch"] != 96
            or item["state"] != "done"
            or item["attempts"] != 1
            or item["workers"] != workers
            or item["resources"]["cpus"] != 2
            or not item["submitted"] <= begin <= start < stop <= end
            or item["result"] != {"run": job["run"], "stage": "dev", "scored": 1}
        ):
            raise ValueError("Queue record differs from the intended experiment")
        summary = rows[seed]
        if (
            summary["workers"] != workers
            or summary["batch"] != 96
            or summary["attempts"] != 1
            or summary["resumed_clips"] != 0
            or not 0 < summary["replay_s"] <= stop - start
        ):
            raise ValueError("Expected an uninterrupted batch-96 replay")
        spans.append((start, stop))
        seconds[seed] = summary["replay_s"]
    (a, b), (c, d) = sorted(spans)
    overlap = max(0, min(b, d) - c)
    if (parallel == 2) != bool(overlap):
        raise ValueError("Expected concurrent scoring only in the split-worker trial")
    union = b - a + (d - c) - overlap
    return {
        "parallel_jobs": parallel,
        "workers_per_job": workers,
        "queue_s": end - begin,
        "scoring_s": union,
        "outside_scoring_s": end - begin - union,
        "scoring_overlap_s": overlap,
        "replay_s_by_seed": [seconds[s] for s in SEEDS],
        "worker_seconds": sum(seconds.values()) * workers,
    }


def evidence(root, seed):
    info = read(root / "run.json")
    last = checkpoint_ledger(root, 1800)[-1]
    if (
        info["method"] != "nablamimic"
        or info["scope"] != BONES.scope
        or info["seed"] != seed
        or info["recipe"] != "budget30"
        or info["status"] != "completed"
        or last["file"] != SAVE
        or sha(root / "weights" / SAVE) != last["sha256"]
    ):
        raise ValueError("Expected the archived NablaMimic Budget30 terminal policy")
    result, rows = replay_evidence(root / "eval" / SAVE, "dev", last, info)
    fixed = {k: v for k, v in result.items() if k not in ("workers", "attempts", "replay_s", "resumed_clips")}
    return (last, fixed, rows), result


def collect(first, second, reference):
    trials, sources = [], {}
    for seed, root in zip(SEEDS, reference, strict=True):
        sources[seed] = evidence(root, seed)[0]
    fields = (
        "protocol",
        "split",
        "ids_sha256",
        "fixture_sha256",
        "mujoco",
        "ort",
        "xml_sha256",
        "count",
        "batch",
    )
    identity = {k: sources[1][1][k] for k in fields}
    if (
        any(sources[2][1][k] != v for k, v in identity.items())
        or sources[1][2].keys() != sources[2][2].keys()
    ):
        raise ValueError("Expected the same development selection and simulation runtime")
    previous = 0
    for root, order in zip((first, second), ((2, 1), (1, 2)), strict=True):
        for n, begin, end in windows(root, order):
            if begin <= previous:
                raise ValueError("Order trials chronologically without overlap")
            previous = end
            rows = {}
            for seed in SEEDS:
                actual, rows[seed] = evidence(root / str(n) / f"s{seed}", seed)
                if actual != sources[seed]:
                    raise ValueError("Queue replay differs from the original checkpoint or per-motion replay")
            trials.append(timing(root, n, begin, end, read(root / str(n) / "out.json"), rows))
    return {
        "schema": "queue-pair-v1",
        "diagnostic_only": True,
        **identity,
        "workers": 2,
        "method": "nablamimic",
        "recipe": "budget30",
        "policies": [
            {
                "seed": s,
                "checkpoint_sha256": ck["sha256"],
                "policy_sha256": meta["policy_sha256"],
                "steps": {p: r["steps"] for p, r in meta["profiles"].items()},
                "changed_clips": 0,
            }
            for s, (ck, meta, _) in sources.items()
        ],
        "trials": trials,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--reference", nargs=2, type=Path, required=True, metavar=("SEED1", "SEED2"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    save(args.out, collect(args.first.resolve(), args.second.resolve(), args.reference))


if __name__ == "__main__":
    main()
