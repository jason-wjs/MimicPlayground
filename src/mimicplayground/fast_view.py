"""Display paired NablaMimic working-set diagnostics without admitting them to a ranking."""

import math

import numpy as np

from . import nabla_full, transfer_view
from .catalog import BONES
from .compare import RULES
from .nabla import SHARD_SIZE
from .nominations import valid_digest
from .transfer_view import count, measurement

REVISION = "c8b7f89b7184812272759df36f3c9e6f3e40bdaf"
PERIOD = nabla_full.PERIOD
WIDTH = nabla_full.WIDTH
ROWS = 1 + PERIOD * 5 // 2
SCHEDULE = {"ws_shards": WIDTH, "ws_swap": PERIOD, "ckpt_every": PERIOD, "max_replay_rows_per_set": ROWS}


def _actor(row, dataset, seed):
    updates = row["updates"]
    if type(updates) is not int or updates <= 0 or updates % PERIOD:
        raise ValueError("Expected an actor on a working-set boundary")
    # Saving at an exchange precedes training on the next working set. The last shard is short
    # and its position depends on the seed, so counting every shard as full would overstate exposure.
    total = math.ceil(dataset.clips / SHARD_SIZE)
    visible = min(updates // PERIOD * WIDTH, total)
    order = np.random.RandomState(seed).permutation(total)
    clips = sum(min(SHARD_SIZE, dataset.clips - int(i) * SHARD_SIZE) for i in order[:visible])
    first, last = row["first_all_shards_save_s"], measurement(row["checkpoint_s"])
    peak = count(row["max_logged_replay_rows"], ROWS)
    if (
        row["training_recipe"] != (nabla_full.CONTROL if dataset is BONES else nabla_full.RECIPE)
        or count(row["last_actor_shards_available"]) != visible
        or count(row["last_actor_clips_available"], dataset.clips) != clips
        or not 0 < last <= nabla_full.BUDGET
        or peak == 0
        or (first is not None) != (visible == total)
        or first is not None
        and not 0 < measurement(first) <= last
    ):
        raise ValueError("Actor coverage or timing differs from the working-set schedule")
    return {
        "updates": updates,
        "seconds": last,
        "shards": visible,
        "clips": clips,
        "all_s": first,
        "peak_rows": peak,
    }


def checked(raw):
    """Expose per-seed pairs as they arrive. A mean needs the complete six-policy intersection."""
    transfer_view.identity(
        raw,
        {
            "schema": "scaling-g1-nabla-fast-v1",
            "study": "fast-rotation",
            "study_revision": REVISION,
            "working_set": SCHEDULE,
            "budget_s": nabla_full.BUDGET,
        },
    )
    seeds = raw["seeds"]
    if raw["complete"] is not (seeds == RULES["formal_seeds"]) or any(
        not valid_digest(entry["nabla_cache_sha256"]) for entry in raw["training_sets"].values()
    ):
        raise ValueError("Inconsistent fast-rotation study or shard cache")
    return transfer_view.series(raw, "nablamimic", "fast-rotation", seeds, _actor)
