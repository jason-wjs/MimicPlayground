"""Validate held-out learning curves against the released one-hour policies."""

import math
from itertools import product
from statistics import mean, stdev

from . import transfer_view as transfer
from .compare import RULES
from .full_heldout import CLIPS
from .nominations import valid_digest
from .sim import PROFILES

CUTS = [900, 1800, 2700, 3600]
SCOPES = tuple(d.scope for d in transfer.SETS)
OUTCOMES = ("common_success", "common_failed", "recovered", "lost")
HASHES = ("checkpoint_sha256", "policy_sha256")
METRICS = {"mpjpe": "mpjpe_mm", "drift": "root_xy_cm"}


def _identity(row):
    pair = tuple(row.get(k) for k in HASHES)
    if not all(map(valid_digest, pair)):
        raise ValueError("Expected both one-hour policy digests")
    return pair


def _index(data, group, keys, expected):
    index = {}
    for row in data[group]:
        key = tuple(row[k] for k in keys)
        if (
            row["recipe"] != "study"
            or key in index
            or "seed" in keys
            and type(row["seed"]) is not int
            or "cut_s" in keys
            and type(row["cut_s"]) is not int
        ):
            raise ValueError("Unexpected or duplicate one-hour history record")
        index[key] = row
    if index.keys() != expected:
        raise ValueError("Incomplete one-hour history or unexpected method")
    return index


def _intersection(n, sizes):
    """Each input set is contained in the same 296-element universe."""
    if not max(0, CLIPS - sum(CLIPS - v for v in sizes)) <= n <= min(sizes):
        raise ValueError("Impossible shared set across training checkpoints")
    return n


def _value(x, n):
    if n:
        return transfer.measurement(x)
    if x is not None:
        raise ValueError("An empty shared set has no position error")
    return None


def _matches(x, y):
    return math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-10)


def _trial(rows, pairs, method, seed, profile, layout, actors, final_rows, final_pairs):
    points, support, previous = [], set(), {}
    saved = set()
    for cut in CUTS:
        key = method, seed, profile
        pair = pairs[*key, cut]
        common, failed, recovered, lost = (transfer.count(pair[k]) for k in OUTCOMES)
        if (
            pair.get("same_gpu") is not True
            or pair.get("same_cache_start") is not True
            or common + failed + recovered + lost != CLIPS
            or cut == CUTS[-1]
            and any(pair[k] != final_pairs[key][k] for k in OUTCOMES)
        ):
            raise ValueError("Inconsistent one-hour success counts or training controls")
        point = {"cut": cut, "common": common, "lost": lost, "recovered": recovered}
        for scope, misses in zip(SCOPES, (failed + recovered, failed + lost), strict=True):
            row = rows[*key, cut, scope]
            n = transfer.count(row["shared_clips"])
            support.add(n)
            seconds, update = transfer.measurement(row["checkpoint_s"]), row["updates"]
            digests = _identity(row)
            actor = seconds, update, *digests
            slot = method, seed, scope, cut
            if (
                row["training_reference"] != layout
                or transfer.count(row["heldout_clips"]) != CLIPS
                or transfer.count(row["heldout_failed"]) != misses
                or transfer.measurement(row["heldout_success"]) != 1 - misses / CLIPS
                or not cut - 900 < seconds <= cut
                or update is None
                and (method != "mimicnow" or cut == CUTS[-1])
                or update is not None
                and (type(update) is not int or update <= previous.get(scope, 0))
                or actors.setdefault(slot, actor) != actor
                or any((scope, k, digest) in saved for k, digest in zip(HASHES, digests, strict=True))
            ):
                raise ValueError("Mismatched policy, time, update or failure count along training")
            saved.update((scope, k, digest) for k, digest in zip(HASHES, digests, strict=True))
            if update is not None:
                previous[scope] = update
            point[scope] = {
                "seconds": seconds,
                "updates": update,
                "failed": misses,
                **{k: _value(row[f"shared_{metric}"], n) for k, metric in METRICS.items()},
            }
            if cut == CUTS[-1]:
                last = final_rows[*key, scope]
                if actor != (last["checkpoint_s"], last["updates"], *_identity(last)):
                    raise ValueError("One-hour history ends at a different saved policy")
                if (
                    n
                    and common == n
                    and any(
                        not _matches(point[scope][k], last[f"paired_{metric}"])
                        for k, metric in METRICS.items()
                    )
                ):
                    raise ValueError("One-hour scores differ on the same shared motions")
        points.append(point)
    if len(support) != 1:
        raise ValueError("Use one shared success set across all eight policies")
    n = _intersection(support.pop(), [p["common"] for p in points])
    return {"clips": n, "points": points}


def _matched(rows, method, profile, trials, endpoints):
    """Pool the same motions across all three seeds and all eight policies in each."""
    sizes = [t["clips"] for t in trials]
    n = _intersection(transfer.count(rows[method, profile, CUTS[0], SCOPES[0]]["clips"]), sizes)
    # Each seed's history can only remove motions from its own endpoint pair.
    terminal = endpoints[method, profile, SCOPES[0]]["clips"]
    removed = sum(t["points"][-1]["common"] - t["clips"] for t in trials)
    if not terminal - removed <= n <= terminal:
        raise ValueError("History support disagrees with the matched one-hour endpoint")
    points = []
    for i, cut in enumerate(CUTS):
        point = {"cut": cut}
        for scope in SCOPES:
            row = rows[method, profile, cut, scope]
            if (
                row["seeds"] != RULES["formal_seeds"]
                or any(type(s) is not int for s in row["seeds"])
                or transfer.count(row["clips"]) != n
            ):
                raise ValueError("Expected three matched seeds with constant support")
            point[scope] = {}
            for k, metric in METRICS.items():
                avg = _value(row[f"mean_{metric}"], n)
                sd = _value(row[f"sd_{metric}"], n)
                if n and max(sizes) == n:
                    values = [trial["points"][i][scope][k] for trial in trials]
                    if not _matches(avg, mean(values)) or not _matches(sd, stdev(values)):
                        raise ValueError("One-hour mean or spread differs from matched policy observations")
                if cut == CUTS[-1] and n and n == terminal:
                    end = endpoints[method, profile, scope]
                    if not _matches(avg, transfer.measurement(end[f"mean_{metric}"])) or not _matches(
                        sd, transfer.measurement(end[f"sd_{metric}"])
                    ):
                        raise ValueError("One-hour means disagree on the same 24-policy intersection")
                point[scope][k] = avg
                point[scope][k + "_sd"] = sd
        points.append(point)
    return {"clips": n, "points": points}


def attach(data, last, result, layouts):
    """History can lag the final-policy report. Do not infer missing time points."""
    transfer.identity(
        data,
        {
            "schema": "scaling-g1-long-curve-v1",
            "study": "long3600-history",
            "budget_s": CUTS[-1],
            "cuts": CUTS,
            "ort": last["ort"],
        },
    )
    seeds = data["seeds_by_method"]
    if (
        seeds.keys() != layouts.keys()
        or not any(seeds.values())
        or any(type(t) is not int for t in data["cuts"])
        or any(
            not isinstance(items, list)
            or any(type(s) is not int for s in items)
            or items != last["seeds_by_method"][m][: len(items)]
            for m, items in seeds.items()
        )
        or data["complete"] is not all(items == RULES["formal_seeds"] for items in seeds.values())
    ):
        raise ValueError("Inconsistent matched history seeds or cutoffs")
    # The endpoint report has already passed transfer.series validation.
    keys = ("method", "seed", "profile")
    final_rows = {tuple(r[k] for k in keys) + (r["training_set"],): r for r in last["rows"]}
    final_pairs = {tuple(r[k] for k in keys): r for r in last["pairs"]}
    final_matched = {(r["method"], r["profile"], r["training_set"]): r for r in last["matched"]}
    expected = {(m, s, p, t) for m, items in seeds.items() for s, p, t in product(items, PROFILES, CUTS)}
    pairs = _index(data, "pairs", (*keys, "cut_s"), expected)
    rows = _index(data, "rows", (*keys, "cut_s", "training_set"), {(*k, d) for k in expected for d in SCOPES})
    matched = _index(
        data,
        "matched",
        ("method", "profile", "cut_s", "training_set"),
        {
            (m, p, t, d)
            for m, items in seeds.items()
            if items == RULES["formal_seeds"]
            for p, t, d in product(PROFILES, CUTS, SCOPES)
        },
    )
    actors = {}
    for method, items in seeds.items():
        if not items:
            continue
        for name, profile in result[method]["profiles"].items():
            trials = []
            for pair in profile["pairs"]:
                if pair["seed"] not in items:
                    continue
                trial = _trial(
                    rows, pairs, method, pair["seed"], name, layouts[method], actors, final_rows, final_pairs
                )
                pair["history"] = trial
                trials.append(trial)
            if items == RULES["formal_seeds"]:
                profile["history"] = _matched(matched, method, name, trials, final_matched)
