"""Display paired NablaMimic working-set diagnostics without admitting them to a ranking."""

import math
import re
from itertools import product

import numpy as np

from . import full, nabla_full
from . import full_heldout as held
from .catalog import BONES, FULL
from .compare import RULES
from .nabla import SHARD_SIZE
from .nominations import selection_digest, valid_digest
from .sim import PROFILES

SETS = (BONES, FULL)
REVISION = "c8b7f89b7184812272759df36f3c9e6f3e40bdaf"
PERIOD = nabla_full.PERIOD
WIDTH = nabla_full.WIDTH
ROWS = 1 + PERIOD * 5 // 2
SCHEDULE = {"ws_shards": WIDTH, "ws_swap": PERIOD, "ckpt_every": PERIOD, "max_replay_rows_per_set": ROWS}


def _number(x):
    if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
        raise ValueError("Invalid fast-rotation measurement")
    return x


def _count(x, limit=held.CLIPS):
    if type(x) is not int or not 0 <= x <= limit:
        raise ValueError("Invalid fast-rotation count")
    return x


def _identity(raw):
    seeds = raw["seeds"]
    spec = {
        "schema": "scaling-g1-nabla-fast-v1",
        "protocol": held.PROTOCOL,
        "split": "all296",
        "selection_sha256": held.SELECTION_SHA,
        "ids_sha256": selection_digest(range(held.CLIPS)),
        "xml_sha256": held.XML_SHA,
        "revision": held.REVISION,
        "states": held.STATES_SHA,
        "fixture_sha256": held.FIXTURE_SHA,
        "training_index_sha256": full.INDEX_SHA,
        "init": "p_init",
        "mujoco": "3.7.0",
        "study": "fast-rotation",
        "study_revision": REVISION,
        "profiles": list(PROFILES),
        "working_set": SCHEDULE,
        "budget_s": nabla_full.BUDGET,
    }
    if (
        any(raw.get(k) != v for k, v in spec.items())
        or not seeds
        or any(type(s) is not int for s in seeds)
        or seeds != RULES["formal_seeds"][: len(seeds)]
        or raw["complete"] is not (seeds == RULES["formal_seeds"])
        or raw["diagnostic_only"] is not True
        or raw["timing_eligible"] is not False
        or not re.fullmatch(r"\d+\.\d+\.\d+", raw["ort"])
    ):
        raise ValueError("Expected a matched fast-rotation study on 296 independent G1 references")
    sets = raw["training_sets"]
    for dataset in SETS:
        entry = sets[dataset.scope]
        expected = {
            "protocol": dataset.protocol,
            "revision": FULL.revision if dataset is FULL else "local-v003",
            "states": full.STATES_SHA if dataset is FULL else full.PREFIX_STATES_SHA,
        }
        if dataset is FULL:
            expected.update(
                fixture_sha256=full.FIXTURE_SHA, index_sha256=full.INDEX_SHA, names_sha256=full.NAMES_SHA
            )
        else:
            expected["fixture_sha256"] = "1499ee5644dd5ef9854a6175ed4df85b56b3389f27df34b14a38d910814230b2"
        if any(entry.get(k) != v for k, v in expected.items()) or not valid_digest(
            entry["nabla_cache_sha256"]
        ):
            raise ValueError("Unexpected training library in fast-rotation study")
    return seeds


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
    first, last = row["first_all_shards_save_s"], _number(row["checkpoint_s"])
    peak = _count(row["max_logged_replay_rows"], ROWS)
    if (
        row["training_recipe"] != (nabla_full.CONTROL if dataset is BONES else nabla_full.RECIPE)
        or _count(row["last_actor_shards_available"]) != visible
        or _count(row["last_actor_clips_available"], dataset.clips) != clips
        or not 0 < last <= nabla_full.BUDGET
        or peak == 0
        or (first is not None) != (visible == total)
        or first is not None
        and not 0 < _number(first) <= last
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


def _index(rows, fields, expected):
    data = {}
    for row in rows:
        key = tuple(row[k] for k in fields)
        if (
            row["method"] != "nablamimic"
            or row["recipe"] != "fast-rotation"
            or "seed" in fields
            and type(row["seed"]) is not int
            or key in data
        ):
            raise ValueError("Duplicate or unrelated fast-rotation result")
        data[key] = row
    if data.keys() != set(expected):
        raise ValueError("Incomplete fast-rotation results")
    return data


def _pair(trials, pair, profile, seed, actors):
    a, b, c, d = (_count(pair[k]) for k in ("common_success", "common_failed", "recovered", "lost"))
    if a + b + c + d != held.CLIPS:
        raise ValueError("The paired outcomes do not cover the held-out set")
    values = {"seed": seed, "common": a, "both_failed": b, "recovered": c, "lost": d}
    for dataset, failed in zip(SETS, (b + c, b + d), strict=True):
        key = seed, dataset.scope
        trial = trials[profile, *key]
        actor = _actor(trial, dataset, seed)
        if (
            actors.setdefault(key, actor) != actor
            or _count(trial["heldout_clips"]) != held.CLIPS
            or _count(trial["heldout_failed"]) != failed
            or _number(trial["heldout_success"]) != 1 - failed / held.CLIPS
            or _count(trial["paired_clips"]) != a
            or (trial["paired_mpjpe_mm"] is None) != (a == 0)
        ):
            raise ValueError("Inconsistent fast-rotation policy or held-out result")
        values[dataset.scope] = actor | {
            "failed": failed,
            "mpjpe": _number(trial["paired_mpjpe_mm"]) if a else None,
        }
    # The paired summary and per-row means use two different summation algorithms.
    observed = pair["full_minus_bones_mpjpe_mm"]
    diff = values[FULL.scope]["mpjpe"] - values[BONES.scope]["mpjpe"] if a else None
    if (
        (observed is None) != (not a)
        or a
        and (
            type(observed) not in (int, float)
            or not math.isclose(observed, diff, abs_tol=1e-10, rel_tol=1e-12)
        )
    ):
        raise ValueError("Inconsistent paired MPJPE change")
    return values | {"delta": diff}


def _matched(rows, pairs):
    # All three pair intersections bound the six-policy intersection. Re-derive its mean
    # when the same paired set survives across every seed.
    from statistics import mean, stdev

    counts = [item["common"] for item in pairs]
    n = _count(rows[0]["clips"])
    if not max(0, sum(counts) - 2 * held.CLIPS) <= n <= min(counts):
        raise ValueError("Implausible six-policy success intersection")
    result = {"clips": n}
    for dataset, row in zip(SETS, rows, strict=True):
        if (
            _count(row["clips"]) != n
            or row["seeds"] != RULES["formal_seeds"]
            or any(type(seed) is not int for seed in row["seeds"])
        ):
            raise ValueError("Missing matched fast-rotation seed")
        if n:
            value, sd = _number(row["mean_mpjpe_mm"]), _number(row["sd_mpjpe_mm"])
            if max(counts) == n:
                sample = [pair[dataset.scope]["mpjpe"] for pair in pairs]
                if not math.isclose(value, mean(sample)) or not math.isclose(
                    sd, stdev(sample), abs_tol=1e-10
                ):
                    raise ValueError("Inconsistent matched comparison")
        else:
            if row.get("mean_mpjpe_mm") is not None or row.get("sd_mpjpe_mm") is not None:
                raise ValueError("Empty matched comparison carries a score")
            value = sd = None
        result[dataset.scope] = {"mpjpe": value, "sd": sd}
    return result


def checked(raw):
    """Expose per-seed pairs as they arrive. A mean needs the complete six-policy intersection."""
    seeds = _identity(raw)
    scopes = [d.scope for d in SETS]
    trials = _index(raw["rows"], ("profile", "seed", "training_set"), product(PROFILES, seeds, scopes))
    changes = _index(raw["pairs"], ("profile", "seed"), product(PROFILES, seeds))
    matched = _index(
        raw["matched"], ("profile", "training_set"), product(PROFILES, scopes) if raw["complete"] else ()
    )
    profiles, actors = {}, {}
    for condition in PROFILES:
        pairs = [_pair(trials, changes[condition, s], condition, s, actors) for s in seeds]
        means = _matched([matched[condition, s] for s in scopes], pairs) if matched else None
        profiles[condition] = {"pairs": pairs, "matched": means}
    return {"seeds": seeds, "profiles": profiles}
