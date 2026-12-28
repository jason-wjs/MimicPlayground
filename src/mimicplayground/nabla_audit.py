"""Check the upstream replay diagnostics and observed BONES working-set sequence."""

import json
import math
import re

import numpy as np


def _first_handoff(weights, cfg, last_iteration):
    from .nabla import CLIPS, SHARD_SIZE

    width, period = cfg["ws_shards"], cfg["ws_swap"]
    total = math.ceil(CLIPS / SHARD_SIZE)
    if not 0 < width <= total or period <= 0:
        raise ValueError("Invalid NablaMimic working-set schedule")
    order = np.random.RandomState(cfg["seed"]).permutation(total).tolist()
    count = 0
    with (weights / "working_sets.jsonl").open() as stream:
        for i, line in enumerate(stream):
            indices = (order[(i * width + j) % total] for j in range(width))
            expected = {f"shard_{k:05d}": min(SHARD_SIZE, CLIPS - k * SHARD_SIZE) for k in indices}
            if list(json.loads(line)["shards"].items()) != list(expected.items()):
                raise ValueError(f"Unexpected NablaMimic shard order or size at handoff {i}")
            count += 1
    # The trainer logs after every tenth update and exchanges the set before
    # saving. A timeout can catch the next exchange just before its log row.
    if not last_iteration // period + 1 <= count <= (last_iteration + 10) // period + 1:
        raise ValueError("Working-set count disagrees with the upstream training log")
    return (math.ceil(total / width) - 1) * period if count * width >= total else None


def _first_save(path, handoff):
    if handoff is None or not path.exists():
        return None
    for ckpt in json.loads(path.read_text()):
        match = re.fullmatch(r"ckpt_(\d+)\.npz", ckpt["file"])
        if not match or not 0 < ckpt["seconds"] < math.inf:
            raise ValueError("Invalid NablaMimic observer record")
        # The save at the handoff still contains the previous set's actor.
        if int(match[1]) > handoff:
            return ckpt["seconds"]
    return None


def training_metrics(root):
    """Add coverage timing for runs with the pinned trainer configuration."""
    from .nabla import training_metrics as read_metrics

    stats = read_metrics(root)
    weights = root / "weights"
    config = weights / "config.json"
    if not config.exists():
        return stats
    with (weights / "log.jsonl").open() as stream:
        for row in map(json.loads, stream):
            if row["engine_diag"]["replay_mismatch_worlds"]:
                raise ValueError(f"NablaEngine replay mismatch at iteration {row['iter']}")
    update = _first_handoff(weights, json.loads(config.read_text()), stats["last_logged_iteration"])
    return stats | {
        "first_all_shards_update": update,
        "first_all_shards_save_s": _first_save(root / "checkpoints.json", update),
    }
