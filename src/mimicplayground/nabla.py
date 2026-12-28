"""NablaMimic's BONES recipe and reference-only policy features."""

import json
import math
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

import numpy as np

from .data import CLIPS, FRAMES, sha
from .g1 import Q0, TRACKED

# Match the clip count and shuffle seed of nablamimic.bones.convert.
SHARD_SIZE = 2_000


def shards(clips):
    shuffled = list(clips)
    random.Random(1).shuffle(shuffled)
    for i in range(0, len(shuffled), SHARD_SIZE):
        yield f"shard_{i // SHARD_SIZE:05d}", shuffled[i : i + SHARD_SIZE]


def reference(frames):
    """The intrinsic goal of TrackingEnv._goal_features, from frame t through t+9."""
    rot = frames[:, :, 3:12].reshape(-1, 10, 3, 3)
    yaw = np.arctan2(rot[..., 1, 0], rot[..., 0, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    vx, vy, vz = frames[..., 12], frames[..., 13], frames[..., 14]
    linear = np.stack((c * vx + s * vy, c * vy - s * vx, vz), axis=-1)
    omega = np.einsum("btji,btj->bti", rot, frames[..., 15:18])
    return np.concatenate(
        (
            frames[..., 18:47] - Q0,
            frames[..., 47:] * 0.2,
            -rot[..., 2, :],
            omega * 0.5,
            linear,
            frames[..., 2:3],
        ),
        axis=2,
        dtype=np.float32,
    )


def validate_cache(store, cache):
    """Check the offline cache before starting the common wall clock."""
    meta = json.loads((store / "library.json").read_text())
    info = json.loads((cache / "index.json").read_text())
    clips = info["clips"]
    if (
        info["states_sha256"] != meta["states_sha256"]
        or info["fps"] != 50
        or info["bodies"] != TRACKED
        or info["skipped"]
        or info["frames"] != FRAMES
        or len(clips) != CLIPS
    ):
        raise ValueError("Expected the complete BONES-129514 NablaMimic cache")
    paths = []
    for shard, items in shards(meta["motions"]):
        paths.append(cache / f"{shard}.npz")
        offset = 0
        for c in items:
            length = c["resampled_frames"]
            expected = {"shard": shard, "offset": offset, "length": length}
            if clips.get(c["name"]) != expected:
                raise ValueError("NablaMimic cache has unexpected clip bounds, filters or order")
            offset += length
    with ThreadPoolExecutor(max_workers=4) as pool:
        if info["sha256"] != {p.name: h for p, h in zip(paths, pool.map(sha, paths), strict=True)}:
            raise ValueError("NablaMimic shard checksum mismatch")


def command(root, py, store, out, seed, smoke, recipe, cache):
    if smoke:
        raise ValueError("NablaMimic requires the full BONES-129514 store")
    cache = cache or store / "nabla"
    validate_cache(store, cache)
    base = [
        py,
        "-u",
        str(Path("tools/nabla_train.py").resolve()),
        "--config",
        str(root / "configs/bones.args"),
        "--motion-lib",
        str(cache),
        "--seed",
        str(seed),
        "--out",
        str(out / "weights"),
    ]
    if recipe == "budget30":
        return base + ["--ws-swap", "320", "--ckpt-every", "64"]
    return base


def training_metrics(root):
    weights = root / "weights"
    if any((weights / f).exists() for f in ("DIVERGED", "HALTED")):
        raise ValueError("NablaMimic training stopped on a numerical error")
    with (weights / "log.jsonl").open() as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        raise ValueError("No training log rows")
    for row in rows:
        diag = row["engine_diag"]
        if (
            not all(
                math.isfinite(row[k])
                for k in ("actor_loss", "critic_loss", "grad_norm", "iter_s", "rew_mean")
            )
            or not all(math.isfinite(v) for v in row["grad_norms"])
            or row["iter_s"] <= 0
            or diag["nonfinite_rows"]
            or diag["nonfinite_cotangent_rows"]
        ):
            raise ValueError(f"Nonfinite NablaMimic statistics at iteration {row['iter']}")
    loaded = {}
    with (weights / "working_sets.jsonl").open() as f:
        for line in f:
            loaded.update(json.loads(line)["shards"])
    return {
        "last_logged_iteration": rows[-1]["iter"],
        "logged_steps": rows[-1]["env_steps"],
        "median_iters_s": median(1 / row["iter_s"] for row in rows),
        "shards_loaded": len(loaded),
        "clips_loaded": sum(loaded.values()),
    }
