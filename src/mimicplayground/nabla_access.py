"""Matched BONES outcomes by NablaMimic working-set order within a recipe."""

import math
import re
from itertools import combinations

import numpy as np

from . import final_pairs, nabla
from .boards import checkpoint_ledger
from .catalog import BONES
from .compare import RULES, read
from .data import sha
from .method_pairs import BINS, ERRORS, SEEDS
from .nabla_audit import training_metrics
from .nominations import valid_digest
from .score import verified_digest
from .sim import PROFILES

SCHEMA = "nabla-bones-shard-order-v1"
METHOD = "nablamimic"
# First two sets account for all access in Official. Budget30 rotates faster.
SCHEDULE = {"official": (2000, 250), "budget30": (320, 64)}
TRACKED = ("nabla_adapter_sha256", "nabla_train_sha256", "nabla_cache_sha256", "adapter_sha256")


def _order():
    size = math.ceil(BONES.clips / nabla.SHARD_SIZE)
    first = np.zeros(size, dtype=np.uint8)
    for i, seed in enumerate(SEEDS):
        first[np.random.RandomState(seed).permutation(size)[:16]] |= 1 << i
    return first


def membership():
    """Shuffle store positions with the same fixed shuffle as the training cache."""
    order = _order()
    masks = np.empty(BONES.clips, dtype=np.uint8)
    for i, (_, ids) in enumerate(nabla.shards(range(BONES.clips))):
        masks[ids] = order[i]
    return masks


def _counts():
    # A public verifier needs only the shard sizes. No private motion list is read.
    masks = _order()
    totals = np.bincount(masks, minlength=BINS) * nabla.SHARD_SIZE
    totals[masks[-1]] -= int(totals.sum()) - BONES.clips
    return totals.tolist()


def policies(ranked, recipe):
    if not isinstance(recipe, str) or recipe not in SCHEDULE:
        raise ValueError("Expected a NablaMimic BONES recipe")
    keys = [(BONES.scope, METHOD, recipe, seed) for seed in SEEDS]
    runs, digest, setups = final_pairs.resolve(ranked, keys)
    if (
        any(cfg != setups[0] for cfg in setups)
        or setups[0]["protocol"] != BONES.protocol
        or setups[0]["clips"] != BONES.clips
        or not all(valid_digest(setups[0][k]) for k in TRACKED)
    ):
        raise ValueError("Mismatched NablaMimic implementation or library")
    return runs, digest


def _check_save(recipe, row, update):
    period, cadence = SCHEDULE[recipe]
    official = recipe == "official"
    # The actor recorded at an exchange predates the first update on the incoming set.
    total = math.ceil(BONES.clips / nabla.SHARD_SIZE)
    if (
        type(update) is not int
        or update <= 0
        or update % cadence
        or type(row.get("last_logged_iteration")) is not int
        or not update - 10 <= row["last_logged_iteration"] < update + cadence
        or row.get("shards_loaded") != (16 if official else total)
        or row.get("clips_loaded") != (16 * nabla.SHARD_SIZE if official else BONES.clips)
        or min(total, math.ceil(update / period) * 8) != (16 if official else total)
    ):
        raise ValueError("Final actor does not match the expected training schedule")


def profile(masks, trials, condition):
    """Rows encode schedule membership and columns encode failures, both in formal seed order."""
    pattern = sum(failed[condition].astype(np.uint8) << i for i, (_, failed) in enumerate(trials))
    counts = np.bincount(BINS * masks + pattern, minlength=BINS**2)
    record = {"failures": counts.reshape(BINS, BINS).tolist(), **{key: [] for key in ERRORS}}
    for k in range(BINS):
        shared = (masks == k) & (pattern == 0)
        means = [values[condition][shared].mean(axis=0) for values, _ in trials] if shared.any() else []
        for j, metric in enumerate(ERRORS):
            record[metric].append([float(row[j]) for row in means] if means else None)
    return record


def _direction(record, i, j):
    selected = [k for k in range(BINS) if k & (1 << i) and not k & (1 << j)]
    counts = [sum(record["failures"][k][f] for k in selected) for f in range(BINS)]
    failed = [sum(n for f, n in enumerate(counts) if f & (1 << t)) for t in (i, j)]
    shared = counts[0]
    result = {"count": sum(counts), "failed": failed, "common": shared}
    for metric in ERRORS:
        result[metric] = None
        if shared:
            means = [0.0, 0.0]
            for k in selected:
                weight = record["failures"][k][0] / shared
                if weight:
                    for col, t in enumerate((i, j)):
                        means[col] += weight * record[metric][k][t]
            result[metric] = means
    return result


def summarize(record):
    pairs = []
    for i, j in combinations(range(len(SEEDS)), 2):
        directions = [_direction(record, i, j), _direction(record, j, i)]
        delta = dict.fromkeys(("failure_pp", *ERRORS))
        if all(d["count"] for d in directions):
            delta["failure_pp"] = 50 * sum((d["failed"][0] - d["failed"][1]) / d["count"] for d in directions)
        if all(d["common"] for d in directions):
            for metric in ERRORS:
                delta[metric] = sum((d[metric][0] - d[metric][1]) / 2 for d in directions)
        pairs.append({"seeds": [SEEDS[i], SEEDS[j]], "directions": directions, "balanced": delta})
    return pairs


def _check_profile(r, totals):
    if (
        not isinstance(r, dict)
        or set(r) != {"failures", *ERRORS}
        or any(not isinstance(v, list) or len(v) != BINS for v in r.values())
    ):
        raise ValueError("Incomplete working-set outcomes")
    for k, n in enumerate(_counts()):
        row = r["failures"][k]
        if (
            not isinstance(row, list)
            or len(row) != BINS
            or any(type(v) is not int or v < 0 for v in row)
            or sum(row) != n
        ):
            raise ValueError("Counts disagree with the working-set order")
        for key in ERRORS:
            values = r[key][k]
            if not row[0] and values is None:
                continue
            if (
                not row[0]
                or not isinstance(values, list)
                or len(values) != len(SEEDS)
                or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values)
            ):
                raise ValueError("Invalid error means on shared completions")
    if list(map(sum, zip(*r["failures"], strict=True))) != totals:
        raise ValueError("Failure patterns disagree with the three final policies")


def checked(data, ranked, group):
    if (
        not isinstance(data, dict)
        or set(data) != {"schema", "recipe", "cohort_sha256", "updates", "profiles"}
        or data["schema"] != SCHEMA
        or group["scope"] != BONES.scope
        or group["cohort"] != "comparison"
        or data["recipe"] != group["recipe"]
        or not isinstance(data["updates"], list)
        or len(data["updates"]) != len(SEEDS)
        or not isinstance(data["profiles"], dict)
        or set(data["profiles"]) != set(PROFILES)
    ):
        raise ValueError("Expected one complete BONES shard analysis")
    runs, digest = policies(ranked, data["recipe"])
    reference = group.get("conditions", {}).get("repeatability", {}).get(METHOD)
    if (
        not reference
        or reference["runs"] != [row["run"] for _, row, _ in runs]
        or digest != data["cohort_sha256"]
    ):
        raise ValueError("Working sets do not match this release")
    for (_, row, _), update in zip(runs, data["updates"], strict=True):
        _check_save(data["recipe"], row, update)
    view = {}
    for p, record in data["profiles"].items():
        _check_profile(record, reference["profiles"][p]["failure_patterns"])
        view[p] = summarize(record)
    return {"updates": data["updates"], "profiles": view}


def attach(paths, ranked, groups):
    for path in paths:
        data = read(path)
        if not isinstance(data, dict) or data.get("schema") != SCHEMA:
            raise ValueError("Expected a working-set analysis")
        options = [
            g
            for g in groups
            if g["scope"] == BONES.scope and g["cohort"] == "comparison" and g["recipe"] == data.get("recipe")
        ]
        if len(options) != 1 or "nabla_access" in options[0]:
            raise ValueError("Missing or duplicate BONES comparison for NablaMimic")
        options[0]["nabla_access"] = checked(data, ranked, options[0])


def _source(root, policy):
    manifest, row, source = policy
    info, cfg = read(root / "run.json"), read(root / "weights/config.json")
    period, cadence = SCHEDULE[row["recipe"]]
    if (
        any(type(cfg.get(k)) is not int for k in ("seed", "ws_shards", "ws_swap", "ckpt_every"))
        or type(info.get("seed")) is not int
        or info.get("timing_eligible") is False
        or (root / "pilot.txt").exists()
        or info["budget_s"] != RULES["budget_s"]
        or any(info[k] != row[k] for k in ("method", "recipe", "seed"))
        or info["scope"] != BONES.scope
        or info["status"] != "completed"
        or info["protocol"] != BONES.protocol
        or info["states"] != manifest["states"]
        or info["commit"] != source["upstream"]
        or any(info[k] != source[k] for k in TRACKED)
        or (cfg["seed"], cfg["ws_shards"], cfg["ws_swap"], cfg["ckpt_every"])
        != (row["seed"], 8, period, cadence)
    ):
        raise ValueError("Training manifest or configuration differs from the published run")
    stats = training_metrics(root)
    last = checkpoint_ledger(root, RULES["budget_s"])[-1]
    match = re.fullmatch(r"ckpt_(\d+)\.npz", last["file"])
    if (
        not match
        or any(stats[k] != row[k] for k in ("last_logged_iteration", "shards_loaded", "clips_loaded"))
        or last["seconds"] != row["seconds"]
        or last["sha256"] != source["checkpoint_sha256"]
        or last["sha256"] != sha(root / "weights" / last["file"])
    ):
        raise ValueError("Training records differ from the final saved actor")
    update = int(match[1])
    _check_save(row["recipe"], row, update)
    folder = root / "eval" / last["file"]
    if verified_digest(folder, last, info) != source["policy_sha256"]:
        raise ValueError("Exported policy differs from the ranked actor")
    return update, folder / "final"


def publish(args):
    from .dashboard import load_group
    from .evaluate import save

    ranked = {}
    group = load_group(args.report, ranked=ranked)
    if (
        group["scope"] != BONES.scope
        or group["cohort"] != "comparison"
        or args.out.exists()
        or args.out.is_symlink()
    ):
        raise ValueError("Use a formal BONES report and a fresh output file")
    recipe = group["recipe"]
    runs, digest = policies(ranked, recipe)
    selected = [_source(root, policy) for root, policy in zip(args.runs, runs, strict=True)]
    trials = final_pairs.measure([path for _, path in selected], runs)
    masks = membership()
    data = {
        "schema": SCHEMA,
        "recipe": recipe,
        "cohort_sha256": digest,
        "updates": [n for n, _ in selected],
        "profiles": {p: profile(masks, trials, p) for p in PROFILES},
    }
    view = checked(data, ranked, group)
    save(args.out, data)
    return view
