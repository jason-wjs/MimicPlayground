"""Validate matched transfer pairs and the intersection shared by all six policies."""

import math
import re
from itertools import product

from . import full
from . import full_heldout as held
from .catalog import BONES, FULL
from .compare import RULES
from .nominations import selection_digest
from .sim import PROFILES

SETS = (BONES, FULL)


def measurement(x):
    if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
        raise ValueError("Invalid transfer measurement")
    return x


def count(x, limit=held.CLIPS):
    if type(x) is not int or not 0 <= x <= limit:
        raise ValueError("Invalid transfer count")
    return x


def identity(raw, spec):
    expected = {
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
        "profiles": list(PROFILES),
        **spec,
    }
    if (
        any(raw.get(k) != v for k, v in expected.items())
        or raw["diagnostic_only"] is not True
        or raw["timing_eligible"] is not False
        or not re.fullmatch(r"\d+\.\d+\.\d+", raw["ort"])
    ):
        raise ValueError("Expected a matched transfer study on 296 independent G1 references")
    sets = raw["training_sets"]
    if set(sets) != {d.scope for d in SETS}:
        raise ValueError("Unexpected transfer study libraries")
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
        if any(entry.get(k) != v for k, v in expected.items()):
            raise ValueError("Unexpected training library in paired transfer study")


def _index(rows, fields, expected):
    data = {}
    for row in rows:
        key = tuple(row[k] for k in fields)
        if ("seed" in fields and type(row["seed"]) is not int) or key in data:
            raise ValueError("Duplicate or unrelated transfer pair result")
        data[key] = row
    if data.keys() != set(expected):
        raise ValueError("Incomplete transfer pair results")
    return data


def _pair(trials, pair, profile, seed, actors, check_actor):
    a, b, c, d = (count(pair[k]) for k in ("common_success", "common_failed", "recovered", "lost"))
    if a + b + c + d != held.CLIPS:
        raise ValueError("The paired outcomes do not cover the held-out set")
    values = {"seed": seed, "common": a, "both_failed": b, "recovered": c, "lost": d}
    for dataset, failed in zip(SETS, (b + c, b + d), strict=True):
        key = seed, dataset.scope
        trial = trials[profile, *key]
        actor = check_actor(trial, dataset, seed)
        if (
            actors.setdefault(key, actor) != actor
            or count(trial["heldout_clips"]) != held.CLIPS
            or count(trial["heldout_failed"]) != failed
            or type(trial["heldout_success"]) not in (int, float)
            or measurement(trial["heldout_success"]) != 1 - failed / held.CLIPS
            or count(trial["paired_clips"]) != a
            or (trial["paired_mpjpe_mm"] is None) != (a == 0)
        ):
            raise ValueError("Inconsistent transfer policy or held-out result")
        values[dataset.scope] = actor | {
            "failed": failed,
            "mpjpe": measurement(trial["paired_mpjpe_mm"]) if a else None,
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
    n = count(rows[0]["clips"])
    if not max(0, sum(counts) - 2 * held.CLIPS) <= n <= min(counts):
        raise ValueError("Implausible six-policy success intersection")
    result = {"clips": n}
    for dataset, row in zip(SETS, rows, strict=True):
        if (
            count(row["clips"]) != n
            or row["seeds"] != RULES["formal_seeds"]
            or any(type(seed) is not int for seed in row["seeds"])
        ):
            raise ValueError("Missing matched transfer seed")
        if n:
            value, sd = measurement(row["mean_mpjpe_mm"]), measurement(row["sd_mpjpe_mm"])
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


def series(raw, method, recipe, seeds, check_actor):
    """Reconstruct the per-profile comparison, keeping a single actor per library and seed."""
    if (
        not seeds
        or any(type(s) is not int for s in seeds)
        or seeds != RULES["formal_seeds"][: len(seeds)]
        or any(
            row["method"] != method or row["recipe"] != recipe
            for group in ("rows", "pairs", "matched")
            for row in raw[group]
        )
    ):
        raise ValueError("Inconsistent method, recipe or seeds for paired transfer")
    scopes = [d.scope for d in SETS]
    trials = _index(raw["rows"], ("profile", "seed", "training_set"), product(PROFILES, seeds, scopes))
    changes = _index(raw["pairs"], ("profile", "seed"), product(PROFILES, seeds))
    matched = _index(
        raw["matched"],
        ("profile", "training_set"),
        product(PROFILES, scopes) if seeds == RULES["formal_seeds"] else (),
    )
    profiles, actors = {}, {}
    for condition in PROFILES:
        pairs = [_pair(trials, changes[condition, s], condition, s, actors, check_actor) for s in seeds]
        means = _matched([matched[condition, s] for s in scopes], pairs) if matched else None
        profiles[condition] = {"pairs": pairs, "matched": means}
    return {"seeds": seeds, "profiles": profiles}
