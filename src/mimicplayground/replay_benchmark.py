"""Measure one CPU worker and detect numerical changes when batching G1 rollouts."""

import os
import resource
import time
from pathlib import Path
from statistics import median

import mujoco
import numpy as np
import onnxruntime

from .data import examples, sha
from .evaluate import save, selection
from .sim import PROFILES, Policy, build_model, rollouts


def synthetic(count):
    motions = [x for _, x in examples()]
    if count < len(motions) or count % len(motions):
        raise ValueError("Use a positive multiple of four synthetic trajectories")
    return [(i, x, x[0, 18:47]) for i, x in enumerate(motions * (count // len(motions)))]


def difference(base, other):
    if not base or base.keys() != other.keys():
        raise ValueError("Benchmark clip identities differ")
    pairs = [(v, other[i]) for i, v in base.items()]
    return {
        "different_clips": sum(a != b for a, b in pairs),
        "different_terminations": sum(a["failed"] != b["failed"] for a, b in pairs),
        "max_step_difference": max(abs(a["steps"] - b["steps"]) for a, b in pairs),
        "max_mpjpe_difference_mm": float(max(abs(a["mpjpe_mm"] - b["mpjpe_mm"]) for a, b in pairs)),
    }


def sweep(model, policy, clips, profile, batches, repeats):
    """Warm all shapes and rotate trial order. Use the first batch size as the reference."""
    if (
        not batches
        or len(set(batches)) != len(batches)
        or not 1 <= min(batches) <= max(batches) <= len(clips)
        or repeats < 1
    ):
        raise ValueError("Provide distinct positive batch sizes up to the clip count and positive repeats")

    def trial(batch):
        result = {}
        for start in range(0, len(clips), batch):
            result.update(rollouts(model, policy, clips[start : start + batch], profile))
        if len(result) != len(clips):
            raise ValueError("Incomplete or duplicate rollout")
        return result

    reference = {batch: trial(batch) for batch in batches}
    clock = {batch: [] for batch in batches}
    for i in range(repeats):
        shift = i % len(batches)
        for batch in batches[shift:] + batches[:shift]:
            t = time.perf_counter()
            result = trial(batch)
            clock[batch].append(time.perf_counter() - t)
            if reference[batch] != result:
                raise ValueError("Identical batch and policy did not repeat exactly")
    rows = []
    for batch in batches:
        measured = reference[batch]
        steps = sum(row["steps"] for row in measured.values())
        speed = steps / median(clock[batch])
        rows.append(
            {
                "batch": batch,
                "seconds": clock[batch],
                "steps": steps,
                "steps_per_s": speed,
                "relative_throughput": speed / rows[0]["steps_per_s"] if rows else 1.0,
                "failed": sum(row["failed"] for row in measured.values()),
                **difference(reference[batches[0]], measured),
            }
        )
    return rows


def benchmark(a):
    allowed = os.sched_getaffinity(0)
    if a.cpu not in allowed:
        raise ValueError("Choose an available CPU")
    try:
        os.sched_setaffinity(0, {a.cpu})
        policy = Policy(a.policy)
        model = build_model(a.xml)
        if a.store:
            identity, bounds = selection(a.store, "dev", False)
            arr = np.load(a.store / "states.npy", mmap_mode="r", allow_pickle=False)
            bounds.sort(key=lambda x: x[1] - x[2])
            clips = [(i, arr[lo:hi], initial) for i, lo, hi, initial in bounds]
            key = {"selection": "dev", "protocol": identity["protocol"], "ids_sha256": identity["ids_sha256"]}
        else:
            clips = synthetic(a.synthetic)
            key = {"selection": "synthetic-v1"}
        rows = sweep(model, policy, clips, a.profile, a.batches, a.repeats)
        return {
            "schema": "g1-cpu-batch-v1",
            "diagnostic_only": True,
            **key,
            "profile": a.profile,
            "clips": len(clips),
            "mujoco": mujoco.__version__,
            "ort": onnxruntime.__version__,
            "numpy": np.__version__,
            "policy_sha256": sha(a.policy),
            "xml_sha256": sha(a.xml),
            "peak_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "trials": rows,
        }
    finally:
        os.sched_setaffinity(0, allowed)


def configure(sub, default_xml):
    p = sub.add_parser("replay-bench", help=__doc__)
    p.add_argument("policy", type=Path)
    p.add_argument("--xml", type=Path, default=default_xml)
    p.add_argument("--cpu", type=int, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--store", type=Path)
    source.add_argument("--synthetic", type=int, metavar="N")
    p.add_argument("--batches", type=int, nargs="+", default=[96, 32, 192])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--profile", choices=PROFILES, default="nominal")
    p.add_argument("--out", type=Path, required=True)


def run(a):
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    result = benchmark(a)
    save(a.out, result)
    return result
