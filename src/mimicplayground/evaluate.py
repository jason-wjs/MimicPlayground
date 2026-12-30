"""Replay from frame zero. Keep global clip IDs across all subsets and workers."""

import hashlib
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime

from .data import CLIPS, examples, library, sha
from .sim import PROFILES, Policy, build_model, rollouts

SIZES = {"quick": 32, "dev": 512, "screen": 4096, "full": CLIPS}
PROTOCOL = "boneseed-g1-h100-v1"


def save(path, obj):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def ids_digest(ids):
    return hashlib.sha256(np.fromiter(ids, dtype="<i8").tobytes()).hexdigest()


def selection(store, split, raw):
    if store is None:
        return {"scope": "smoke", "states": "synthetic-v1", "init": "raw"}, [
            (i, 0, len(x), None) for i, (_, x) in enumerate(examples())
        ]
    meta, _ = library(store)
    fixture = store / "evaluation.npz"
    with np.load(fixture, allow_pickle=False) as data:
        initial, ids = data["initial"], data["ids"]
        if (
            str(data["states"]) != meta["states_sha256"]
            or initial.shape != (CLIPS, 29)
            or not np.isfinite(initial).all()
            or len(np.unique(ids)) != 4096
            or len(ids) != 4096
            or ids.min() < 0
            or ids.max() >= CLIPS
        ):
            raise ValueError("Invalid evaluation fixture")
        if split == "full":
            ids = np.arange(CLIPS)
        elif split == "changed":
            ids = data["changed"]
        else:
            ids = ids[: SIZES[split]]
    bounds = []
    for i in ids.tolist():
        c = meta["motions"][i]
        bounds.append((i, c["start"], c["end_inclusive"] + 1, None if raw else initial[i]))
    return {
        "scope": "bones129k" if split == "full" else "subset",
        "revision": meta["revision"],
        "split": split,
        "ids_sha256": ids_digest(ids),
        "states": meta["states_sha256"],
        "fixture_sha256": sha(fixture),
        "init": "raw" if raw else "p_init",
    }, bounds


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
    fail_fast=False,
):
    if workers < 1 or batch < 1 or not profiles or not set(profiles) <= set(PROFILES):
        raise ValueError("Invalid workers, batch or profile")
    identity, bounds = prepared or selection(store, split, raw)
    if fail_fast and (
        tuple(profiles) != ("nominal",)
        or identity.get("scope") != "bones129k"
        or identity.get("split") != "full"
        or len(bounds) != CLIPS
    ):
        raise ValueError("Early stopping requires a full nominal replay")
    _worker.cache_clear()
    parity = Policy(onnx).parity
    out.mkdir(parents=True, exist_ok=False)
    # Group similar lengths to amortize model reads without padding completed clips.
    bounds.sort(key=lambda x: x[1] - x[2])
    size = min(batch, (len(bounds) + workers - 1) // workers)
    jobs = [(xml, onnx, store, bounds[i : i + size], profiles) for i in range(0, len(bounds), size)]
    rows = []
    timings = [] if workers == batch == 1 and tuple(profiles) == ("nominal",) else None
    start = time.monotonic()
    # A Pool terminates outstanding batches on context exit. Keep the regular executor
    # and all batch boundaries unchanged for complete measurements.
    pool = (
        multiprocessing.get_context("spawn").Pool(workers)
        if fail_fast and workers > 1
        else ProcessPoolExecutor(workers)
    )
    with pool, (out / "clips.jsonl").open("x") as f:
        if workers == 1:
            results = (_batch(job, timings) for job in jobs)
        elif fail_fast:
            results = pool.imap_unordered(_batch, jobs, chunksize=1)
        else:
            futures = [pool.submit(_batch, job) for job in jobs]
            results = (f.result() for f in as_completed(futures))
        for group in results:
            for row in group:
                print(json.dumps(row, allow_nan=False), file=f)
            f.flush()
            rows.extend(group)
            if fail_fast and any(r["nominal"]["failed"] for r in group):
                break
    elapsed = time.monotonic() - start
    ids = {r["id"] for r in rows}
    if len(ids) != len(rows) or not ids <= {i[0] for i in bounds}:
        raise ValueError("Unexpected or duplicate motion")
    if len(rows) < len(bounds):
        if not fail_fast or not any(r["nominal"]["failed"] for r in rows):
            raise ValueError("Incomplete replay")
        identity = dict(
            identity, scope="subset", split="witness", ids_sha256=ids_digest(r["id"] for r in rows)
        )
    rows.sort(key=lambda r: r["id"])
    totals = {k: aggregate([r[k] for r in rows]) for k in profiles}
    summary = {
        **identity,
        "count": len(rows),
        "policy_sha256": sha(onnx),
        "xml_sha256": sha(xml),
        "onnx_max_abs_error": parity,
        "profiles": totals,
        "protocol": PROTOCOL,
        "mujoco": mujoco.__version__,
        "ort": onnxruntime.__version__,
        "workers": workers,
        "batch": size,
        "replay_s": elapsed,
    }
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
        np.save(out / "latency_ms.npy", timings)
    save(out / "summary.json", summary)
    return summary
