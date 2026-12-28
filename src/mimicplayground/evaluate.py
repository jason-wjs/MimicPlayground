"""Replay from frame zero. Keep global clip IDs across all subsets and workers."""

import hashlib
import json
import os
import time
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime

from .catalog import BONES, FULL, for_store
from .data import examples, library, sha
from .shards import publication, run_batches
from .sim import PROFILES, Policy, build_model, rollouts

SIZES = {"quick": 32, "dev": 512, "screen": 4096, "full": BONES.clips}
PROTOCOL = BONES.protocol


def save(path, obj):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def selection(store, split, raw):
    if store is None:
        return {"scope": "smoke", "states": "synthetic-v1", "init": "raw"}, [
            (i, 0, len(x), None) for i, (_, x) in enumerate(examples())
        ]
    meta, _ = library(store)
    dataset = for_store(meta)
    fixture = store / "evaluation.npz"
    with np.load(fixture, allow_pickle=False) as data:
        initial, ids = data["initial"], data["ids"]
        if (
            str(data["states"]) != meta["states_sha256"]
            or initial.shape != (dataset.clips, 29)
            or not np.isfinite(initial).all()
            or ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or len(np.unique(ids)) != 4096
            or len(ids) != 4096
            or ids.min() < 0
            or ids.max() >= dataset.clips
        ):
            raise ValueError("Invalid evaluation fixture")
        if split == "full":
            ids = np.arange(dataset.clips)
        elif split == "changed":
            ids = data["changed"]
            if (
                ids.ndim != 1
                or ids.dtype.kind not in "iu"
                or not ids.size
                or len(np.unique(ids)) != len(ids)
                or ids.min() < 0
                or ids.max() >= dataset.clips
            ):
                raise ValueError("Invalid changed IDs in evaluation fixture")
        else:
            ids = ids[: SIZES[split]]
    bounds = []
    for i in ids.tolist():
        c = meta["motions"][i]
        bounds.append((i, c["start"], c["end_inclusive"] + 1, None if raw else initial[i]))
    identity = {
        "scope": dataset.scope if split == "full" else "subset",
        "protocol": dataset.protocol,
        "revision": meta["revision"],
        "split": split,
        "ids_sha256": hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
        "states": meta["states_sha256"],
        "fixture_sha256": sha(fixture),
        "init": "raw" if raw else "p_init",
    }
    if dataset is FULL:
        identity.update(index_sha256=meta["index_sha256"], names_sha256=meta["names_sha256"])
    return identity, bounds


@lru_cache(maxsize=1)
def _worker(xml, onnx, store):
    frames = np.load(store / "states.npy", mmap_mode="r") if store else [x for _, x in examples()]
    return build_model(xml), Policy(onnx), frames


def _batch(job, timings=None):
    xml, onnx, store, bounds, profiles = job
    m, p, arr = _worker(xml, onnx, store)
    clips = []
    for i, lo, hi, initial in bounds:
        x = arr[lo:hi] if store else arr[i]
        clips.append((i, x, x[0, 18:47] if initial is None else initial))
    results = {key: rollouts(m, p, clips, key, timings) for key in profiles}
    return [{"id": i, **{k: results[k][i] for k in profiles}} for i, _, _ in clips]


def aggregate(metrics):
    failed = sum(int(m["failed"]) for m in metrics)
    result = {
        "failed": failed,
        "success": 1 - failed / len(metrics),
        "steps": sum(m["steps"] for m in metrics),
    }
    for key in sorted(metrics[0].keys() - {"failed", "steps", "contact_pairs"}):
        values = [m[key] for m in metrics if m[key] is not None]
        result[key] = float(np.mean(values)) if values else None
        if key == "foot_slide_cm_s":
            result["contact_clips"] = len(values)
        if key in ("mpjpe_mm", "end_effector_mm", "joint_mae_deg", "root_xy_cm"):
            result[f"p95_{key}"] = float(np.percentile(values, 95))
    return result


def _reuse(path, base, bounds, batch):
    """Only a whole, verified nominal replay with identical batching can be reused."""
    from .compare import replay

    summary, rows = replay(path)
    if (
        any(summary.get(k) != v for k, v in base.items())
        or set(summary["profiles"]) != {"nominal"}
        or "latency" in summary
        or rows.keys() != {i for i, *_ in bounds}
        or summary["batch"] != batch
    ):
        raise ValueError("Cached nominal replay has different inputs, implementation or batch")
    return rows, {
        "count": len(rows),
        "summary_sha256": sha(path / "summary.json"),
        "clips_sha256": sha(path / "clips.jsonl"),
        "replay_s": summary["replay_s"],
    }


def evaluate(
    onnx,
    xml,
    out,
    store=None,
    workers=1,
    split="full",
    profiles=PROFILES,
    batch=96,
    raw=False,
    *,
    prepared=None,
    resume=False,
    guard=None,
    reuse_nominal=None,
):
    profiles = tuple(profiles)
    if (
        workers < 1
        or batch < 1
        or not profiles
        or len(set(profiles)) != len(profiles)
        or not set(profiles) <= set(PROFILES)
    ):
        raise ValueError("Invalid workers, batch or profile")
    timings = [] if workers == batch == 1 and profiles == ("nominal",) else None
    if timings is not None and resume:
        raise ValueError("A single-core latency measurement must run without resume")
    identity, bounds = prepared or selection(store, split, raw)
    _worker.cache_clear()
    parity = Policy(onnx).parity
    if not bounds or len({b[0] for b in bounds}) != len(bounds):
        raise ValueError("Empty or duplicate motion selection")
    base = {
        **identity,
        "policy_sha256": sha(onnx),
        "xml_sha256": sha(xml),
        "onnx_max_abs_error": parity,
        "protocol": identity.get("protocol", PROTOCOL),
        "mujoco": mujoco.__version__,
        "ort": onnxruntime.__version__,
        "numpy": np.__version__,
        "check_sha256": sha(Path(onnx).with_suffix(".check.npz")),
        "implementation": {
            name: sha(Path(__file__).with_name(name))
            for name in ("g1.py", "sim.py", "evaluate.py", "shards.py", "nabla.py")
        },
    }
    bounds.sort(key=lambda x: x[1] - x[2])
    size = min(batch, (len(bounds) + workers - 1) // workers)
    work = profiles
    reused = None
    if reuse_nominal is not None:
        if profiles != PROFILES or split != "full":
            raise ValueError("Only a final replay can reuse nominal evidence")
        reused, audit = _reuse(Path(reuse_nominal), base, bounds, size)
        base["reused_profiles"] = {"nominal": audit}
        work = tuple(k for k in profiles if k != "nominal")
    inputs = None
    if resume:
        inputs = {
            **base,
            "profiles": list(profiles),
            "batch": batch,
            "clips": len(bounds),
        }
    # Group similar lengths to amortize model reads without padding completed clips.
    rows = []
    start = time.monotonic()
    with publication(out, inputs, size, workers) as (target, journal):
        if journal:
            size = journal.size
        jobs = ((xml, onnx, store, bounds[i : i + size], work) for i in range(0, len(bounds), size))
        with (target / "clips.jsonl").open("x") as f:
            for group in run_batches(jobs, _batch, workers, timings, journal, guard):
                for row in group:
                    if reused is not None:
                        row["nominal"] = reused.pop(row["id"])["nominal"]
                    print(json.dumps(row, allow_nan=False), file=f)
                f.flush()
                rows.extend(group)
        elapsed = time.monotonic() - start
        if {r["id"] for r in rows} != {i[0] for i in bounds} or len(rows) != len(bounds):
            raise ValueError("Incomplete replay")
        rows.sort(key=lambda r: r["id"])
        totals = {k: aggregate([r[k] for r in rows]) for k in profiles}
        summary = {
            **base,
            "count": len(rows),
            "profiles": totals,
            "workers": workers,
            "batch": size,
            "replay_s": elapsed,
        }
        if journal:
            status = journal.record()
            summary.update(
                resumed_clips=journal.reused, attempts=journal.attempt, replay_s=status["active_s"]
            )
        if timings:
            summary["latency"] = {
                "samples": len(timings),
                "p99_ms": float(np.percentile(timings, 99)),
                "affinity": sorted(os.sched_getaffinity(0)),
                "cpu": next(
                    line.split(":", 1)[1].strip()
                    for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")
                ),
            }
            np.save(target / "latency_ms.npy", timings)
        save(target / "summary.json", summary)
        return summary
