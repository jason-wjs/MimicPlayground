"""Full-323K cache and coverage checks for the fast-rotation NablaMimic study."""

import hashlib
import json
import math
import multiprocessing
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import data, full, nabla, nabla_cache
from .catalog import BONES, FULL
from .data import sha
from .g1 import TRACKED

RECIPE = "full-fast-rotation"
CONTROL = "bones-fast-rotation"
REVISION = "bfbb2a6773b4776c17402a34a93ec7589d9c7c18"
WIDTH = 4
PERIOD = 64
PROBE_UPDATES = 352
BUDGET = 1800
XML = {
    "scene_mjx.xml": "112b12e4d2cb3330e5062ff7b331b946c3c37121f35de0bace507d274ef06bda",
    "g1_mjx.xml": "7bf99a486bc3d4f24629dd5ccae30b7c9c3ad595d84e685fbd1e4920d457a61f",
}


def scene(repo):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if commit != REVISION:
        raise ValueError("Use the pinned NablaMimic checkout")
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=repo, check=True)
    model = repo / "third_party/mujoco_menagerie/unitree_g1"
    if any(sha(model / name) != digest for name, digest in XML.items()):
        raise ValueError("Unexpected Menagerie G1 model")
    return model / "scene_mjx.xml"


def library(store, *, bones_control=False, verify=True):
    """The matched control must use the exact original prefix of Full-323K."""
    if not bones_control:
        return full.library(store, verify=verify)[0]
    if sha(store / "library.json") != full.PREFIX_SHA:
        raise ValueError("Use the local-v003 BONES prefix of Full-323K")
    meta, _ = data.library(store, verify=verify)
    if meta["states_sha256"] != full.PREFIX_STATES_SHA or meta["revision"] != "local-v003":
        raise ValueError("BONES states differ from the Full-323K prefix")
    return meta


def plan(clips, *, bones_control=False):
    """Upstream pads every set to the sum of the largest WIDTH shard lengths."""
    dataset = BONES if bones_control else FULL
    counts = [sum(c["resampled_frames"] for c in items) for _, items in nabla.shards(clips)]
    if len(clips) != dataset.clips or sum(counts) != dataset.frames:
        raise ValueError(f"Expected the complete {dataset.title} store")
    handoff = (math.ceil(len(counts) / WIDTH) - 1) * PERIOD
    return {
        "clips": dataset.clips,
        "frames": dataset.frames,
        # FP32 qpos, qvel and 14 bodies' positions, quaternions and velocities.
        "cache_array_bytes": dataset.frames * (36 + 35 + len(TRACKED) * 13) * 4,
        "shards": len(counts),
        "ws_shards": WIDTH,
        "ws_swap": PERIOD,
        "ckpt_every": PERIOD,
        "capacity_frames": sum(sorted(counts)[-WIDTH:]),
        "max_replay_rows_per_set": 1 + PERIOD * 5 // 2,
        "first_all_shards_update": handoff,
        "first_save_after_all_shards_update": handoff + PERIOD,
    }


def _identity():
    return {
        "fps": 50,
        "bodies": TRACKED,
        "skipped": {},
        "frames": FULL.frames,
        "states_sha256": full.STATES_SHA,
        "library_sha256": full.LIBRARY_SHA,
        "converter_sha256": sha(nabla_cache.__file__),
        "model_sha256": XML,
    }


def prepare(store, repo, cache, workers):
    """Use the original G1 conversion kernel and rebuild the shuffled full library."""
    model = scene(repo)
    meta, _ = full.library(store)
    clips = meta["motions"]
    summary = plan(clips)
    cache.mkdir(parents=True, exist_ok=False)
    jobs = ((model, store, cache / f"{s}.npz", items) for s, items in nabla.shards(clips))
    index, hashes = {}, {}
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for name, digest, entries in pool.imap(nabla_cache._write_shard, jobs):
            index.update(entries)
            hashes[name] = digest
            print(f"{name} {len(index)}/{FULL.clips}", flush=True)
    if len(index) != FULL.clips or sum(c["length"] for c in index.values()) != FULL.frames:
        raise ValueError("Missing or duplicate Full-323K clips")
    temp = cache / "index.tmp"
    temp.write_text(json.dumps(_identity() | {"clips": index, "sha256": hashes}, allow_nan=False))
    temp.replace(cache / "index.json")
    return summary


def validate_cache(clips, cache, workers):
    """Check every boundary and digest before acquiring the GPU or starting the observer."""
    path = cache / "index.json"
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    info = json.loads(raw)
    del raw
    if any(info.get(k) != value for k, value in _identity().items()) or len(info["clips"]) != FULL.clips:
        raise ValueError("Expected an unfiltered Full-323K cache with the pinned converter and G1 model")
    paths = []
    for shard, items in nabla.shards(clips):
        paths.append(cache / f"{shard}.npz")
        offset = 0
        for clip in items:
            length = clip["resampled_frames"]
            if info["clips"].get(clip["name"]) != {"shard": shard, "offset": offset, "length": length}:
                raise ValueError("Full-323K shard boundary, flag or order changed")
            offset += length
    with ThreadPoolExecutor(max_workers=workers) as pool:
        digests = {p.name: v for p, v in zip(paths, pool.map(sha, paths), strict=True)}
    if info["sha256"] != digests or sha(path) != digest:
        raise ValueError("Full-323K shard or index checksum mismatch")
    return digest


def _coverage(weights, seed, iteration, last_save, dataset):
    total = math.ceil(dataset.clips / nabla.SHARD_SIZE)
    order = np.random.RandomState(seed).permutation(total).tolist()
    count = 0
    available = {}
    with (weights / "working_sets.jsonl").open() as stream:
        for i, line in enumerate(stream):
            ids = [order[(i * WIDTH + j) % total] for j in range(WIDTH)]
            expected = [
                (f"shard_{k:05d}", min(nabla.SHARD_SIZE, dataset.clips - k * nabla.SHARD_SIZE)) for k in ids
            ]
            if list(json.loads(line)["shards"].items()) != expected:
                raise ValueError(f"Wrong {dataset.title} shard order or clip count at set {i}")
            count += 1
            if i * PERIOD < last_save:
                available.update(expected)
    # Logs follow every tenth update. A timeout can land between a swap and the next log.
    if not max(iteration, last_save) // PERIOD + 1 <= count <= (iteration + 10) // PERIOD + 1:
        raise ValueError("Study working-set count disagrees with the trainer")
    handoff = (math.ceil(total / WIDTH) - 1) * PERIOD if count * WIDTH >= total else None
    return handoff, available


def audit(run, seed, probe, *, bones_control=False):
    """Audit training and the exact last actor, even when a deadline curtailed coverage."""
    weights = run / "weights"
    cfg = json.loads((weights / "config.json").read_text())
    expected = {
        "git_commit": REVISION,
        "git_dirty": False,
        "seed": seed,
        "ws_shards": WIDTH,
        "ws_swap": PERIOD,
        "ckpt_every": PERIOD,
        "devices": 1,
        "num_envs": 4096,
        "collect_envs": 4096,
        "replay_steps": 1000,
        "utd": 0.4,
        "horizon": 64,
        "lr_decay_steps": 52000,
        "hours": 6,
        "iters": PROBE_UPDATES if probe else 400000,
        "physics": "engine",
        "hist_len": 10,
        "residual_action": True,
        "anchor_to_decoder": True,
        "obs_mode": "anchor_ori",
        "resume": None,
    }
    if any(k not in cfg or cfg[k] != v for k, v in expected.items()):
        raise ValueError("Unexpected fast-rotation training configuration")
    stats = nabla.training_metrics(run)
    iteration = stats["last_logged_iteration"]
    peak = 0
    with (weights / "log.jsonl").open() as stream:
        for i, line in enumerate(stream):
            row = json.loads(line)
            if row["iter"] != i * 10 or row["env_steps"] != (i * 10 + 1) * 4096 * 64:
                raise ValueError("Missing or inconsistent fast-rotation training updates")
            if row["engine_diag"]["replay_mismatch_worlds"]:
                raise ValueError("NablaEngine replay mismatch")
            # One initial row and 2.5 collector steps per update. At an even
            # exchange period the fractional collector accumulator returns to zero.
            rows = 1 + (row["iter"] % PERIOD + 1) * 5 // 2
            if row["replay_fill"] != rows * cfg["collect_envs"]:
                raise ValueError("Collector fill disagrees with working-set resets")
            peak = max(peak, rows)
    records = json.loads((run / "checkpoints.json").read_text())
    if not records:
        raise ValueError("No durable study actor")
    last_save = PROBE_UPDATES if probe else len(records) * PERIOD
    handoff, available = _coverage(weights, seed, iteration, last_save, BONES if bones_control else FULL)
    first = None
    previous = 0
    for i, record in enumerate(records, 1):
        update = min(i * PERIOD, PROBE_UPDATES) if probe else i * PERIOD
        elapsed = record["seconds"]
        if (
            record["file"] != f"ckpt_{update:06d}.npz"
            or not previous < elapsed <= BUDGET
            or sha(weights / record["file"]) != record["sha256"]
        ):
            raise ValueError("Invalid or changed study checkpoint")
        previous = elapsed
        # The actor saved in the exchange iteration still predates the incoming set.
        if handoff is not None and update > handoff and first is None:
            first = elapsed
    if not -10 <= iteration - update <= PERIOD:
        raise ValueError("Last study checkpoint does not agree with the training log")
    if probe and (
        len(records) != math.ceil(PROBE_UPDATES / PERIOD)
        or int((weights / "DONE").read_text()) != PROBE_UPDATES
        or not 0 < PROBE_UPDATES - iteration <= 10
    ):
        raise ValueError("Incomplete exchange probe")
    return stats | {
        "first_all_shards_update": handoff,
        "first_all_shards_save_s": first,
        "last_actor_shards_available": len(available),
        "last_actor_clips_available": sum(available.values()),
        "max_logged_replay_rows": peak,
    }
