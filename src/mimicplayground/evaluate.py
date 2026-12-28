"""Stream clip metrics to disk and aggregate each clip with equal weight."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime

from .data import examples, library, sha
from .sim import PROFILES, Policy, build_model, rollout


@lru_cache(maxsize=1)
def _worker(xml, onnx, store):
    return build_model(xml), Policy(onnx), np.load(store / "states.npy", mmap_mode="r") if store else None


def _clip(job):
    xml, onnx, store, i, lo, hi = job
    m, p, arr = _worker(xml, onnx, store)
    x = arr[lo:hi] if store else list(examples())[i][1]
    return {key: rollout(m, p, x, key, i) for key in PROFILES}


def evaluate(onnx, xml, out, store=None, workers=1, limit=None):
    if workers < 1 or limit is not None and limit < 1:
        raise ValueError("Workers and limit must be positive")
    if store:
        meta, _ = library(store)
        clips = meta["motions"][:limit]
        bounds = [(c["start"], c["end_inclusive"] + 1) for c in clips]
        scope = "subset" if limit is not None else "bones129k"
        identity = meta["states_sha256"]
    else:
        scope = "smoke"
        bounds = [(0, len(x)) for _, x in examples()]
        identity = "synthetic-v1"
    _worker.cache_clear()
    parity = Policy(onnx).parity
    out.mkdir(parents=True, exist_ok=False)
    jobs = ((xml, onnx, store, i, lo, hi) for i, (lo, hi) in enumerate(bounds))
    totals = {key: {"failed": 0} for key in PROFILES}
    with (out / "clips.jsonl").open("x") as f, ProcessPoolExecutor(max_workers=workers) as pool:
        results = (
            map(_clip, jobs)
            if workers == 1
            else pool.map(_clip, jobs, chunksize=min(16, max(1, len(bounds) // workers)))
        )
        for i, row in enumerate(results):
            print(json.dumps({"id": i, **row}, allow_nan=False), file=f)
            for profile, metrics in row.items():
                total = totals[profile]
                total["failed"] += int(metrics["failed"])
                for k, v in metrics.items():
                    if k not in ("failed", "steps"):
                        total[k] = total.get(k, 0.0) + float(v) / len(bounds)
    for s in totals.values():
        s["success"] = 1 - s["failed"] / len(bounds)
    summary = {
        "scope": scope,
        "count": len(bounds),
        "states": identity,
        "policy_sha256": sha(onnx),
        "xml_sha256": sha(xml),
        "onnx_max_abs_error": parity,
        "profiles": totals,
        "protocol": "g1-v0.1",
        "mujoco": mujoco.__version__,
        "ort": onnxruntime.__version__,
    }
    save(out / "summary.json", summary)
    return summary


def save(path, obj):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
