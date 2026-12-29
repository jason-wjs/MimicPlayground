"""Link two independently trained policies without combining their rankings."""

import json
import math
from hashlib import sha256

import numpy as np

from . import conditions
from .catalog import FULL
from .compare import IDENTITY, RULES, read
from .nominations import selection_digest, valid_digest
from .sim import PROFILES

SCHEMA = "g1-official-budget30-pair-v1"
RECIPES = ("official", "budget30")
ENVIRONMENT = (
    *IDENTITY,
    "scope",
    "clips",
    "frames",
    "index_sha256",
    "ordered_names_sha256",
    "rules_sha256",
    "budget_s",
    "gpu",
    "memory_mib",
    "driver",
)
IMPLEMENTATION = (
    "upstream",
    "adapter_sha256",
    "party_loader_sha256",
    "nabla_train_sha256",
    "nabla_adapter_sha256",
    "nabla_cache_sha256",
    "full_loader_sha256",
    "external_adapter_sha256",
    "adapter_contract_sha256",
    "training_reference",
)
EXTRA = {"better", "worse", "median_delta_mm", "p95_delta_mm"}


def _setup(manifest, row):
    source = manifest["runs"][row["run"]]
    if (
        not all(k in manifest for k in ENVIRONMENT)
        or not source.get("upstream")
        or not valid_digest(source.get("adapter_sha256"))
    ):
        return None
    return {k: manifest[k] for k in ENVIRONMENT} | {k: source.get(k) for k in IMPLEMENTATION}


def _differences(left, right):
    return {k for k in left if left[k] != right[k]}


def _resolve(ranked, scope, method, seed):
    if (
        type(seed) is not int
        or seed not in RULES["formal_seeds"]
        or not isinstance(scope, str)
        or not isinstance(method, str)
    ):
        raise ValueError("Expected a formal method and seed")
    pair, stamps = [], []
    for recipe in RECIPES:
        key = scope, method, recipe, seed
        if key not in ranked:
            raise ValueError("Missing a full official or Budget30 result for this seed")
        manifest, row = ranked[key]
        source = manifest["runs"][row["run"]]
        setup = _setup(manifest, row)
        if setup is None:
            raise ValueError("Incomplete recipe provenance")
        if (
            not all(valid_digest(source.get(k)) for k in ("checkpoint_sha256", "policy_sha256"))
            or (manifest["scope"], row["method"], row["recipe"], row["seed"]) != key
            or manifest["recipe"] != recipe
            or row["count"] != manifest["clips"]
        ):
            raise ValueError("Different training implementation, library, hardware or evaluation protocol")
        if stamps and (diff := _differences(setup, stamps[0]["setup"])):
            raise ValueError(f"Recipe settings differ in {', '.join(sorted(diff))}")
        pair.append((manifest, row, source))
        # Do not bind unrelated seeds, timing trials or changes in frontier membership.
        stamps.append(
            {
                "setup": setup,
                "recipe": recipe,
                "method": method,
                "seed": seed,
                "seconds": row["seconds"],
                "checkpoint": source["checkpoint_sha256"],
                "policy": source["policy_sha256"],
            }
        )
    digest = sha256(json.dumps(stamps, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return pair, digest


def _motion_deltas(delta):
    return {
        "better": int(np.count_nonzero(delta < 0)),
        "worse": int(np.count_nonzero(delta > 0)),
        "median_delta_mm": float(np.median(delta)) if len(delta) else None,
        "p95_delta_mm": float(np.percentile(delta, 95)) if len(delta) else None,
    }


def collect(ranked, scope, method, seed, paths):
    """Read one full replay at a time. Pair by motion ID, separately for each condition."""
    pair, digest = _resolve(ranked, scope, method, seed)
    trials = []
    for path, (manifest, row, source) in zip(paths, pair, strict=True):
        n = manifest["clips"]
        _, values, failures, summary = conditions.measure(
            path, source["policy_sha256"], manifest, np.ones(n, dtype=bool)
        )
        if (
            summary.get("ids_sha256") != selection_digest(range(n))
            or scope == FULL.scope
            and (
                summary.get("index_sha256") != manifest["index_sha256"]
                or summary.get("names_sha256") != manifest["ordered_names_sha256"]
            )
        ):
            raise ValueError("Unexpected motion selection or ordering")
        for p in PROFILES:
            prefix = "" if p == "nominal" else p + "_"
            if row[prefix + "failed"] != failures[p].sum() or any(
                not math.isclose(row[prefix + k], summary["profiles"][p][k], rel_tol=1e-10)
                for k in ("mpjpe_mm", "steps")
                if prefix + k in row
            ):
                raise ValueError("Replay measurements differ from the ranked save")
        trials.append((values, failures))

    (left, before), (right, after) = trials
    profiles = {}
    for p in PROFILES:
        shared = ~(before[p] | after[p])
        delta = right[p][shared, 0] - left[p][shared, 0]
        profiles[p] = conditions.changes(before[p], after[p], left[p], right[p]) | _motion_deltas(delta)
    result = {
        "schema": SCHEMA,
        "scope": scope,
        "method": method,
        "seed": seed,
        "pair_sha256": digest,
        "profiles": profiles,
    }
    checked(result, ranked)
    return result


def checked(data, ranked):
    if (
        not isinstance(data, dict)
        or set(data) != {"schema", "scope", "method", "seed", "pair_sha256", "profiles"}
        or data["schema"] != SCHEMA
        or not isinstance(data["profiles"], dict)
        or set(data["profiles"]) != set(PROFILES)
    ):
        raise ValueError("Invalid recipe comparison")
    pair, digest = _resolve(ranked, data["scope"], data["method"], data["seed"])
    if data["pair_sha256"] != digest:
        raise ValueError("Recipe evidence does not match the released policies")
    left, right = [r for _, r, _ in pair]
    for p, change in data["profiles"].items():
        if not isinstance(change, dict) or not EXTRA <= change.keys():
            raise ValueError("Missing per-motion change metrics")
        conditions.check_change(
            p, {k: v for k, v in change.items() if k not in EXTRA}, left, right, left["count"]
        )
        n = change["common"]
        better, worse = change["better"], change["worse"]
        median, p95 = change["median_delta_mm"], change["p95_delta_mm"]
        if (
            any(type(v) is not int or not 0 <= v <= n for v in (better, worse))
            or better + worse > n
            or any(
                (type(v) not in (float, int) or not math.isfinite(v)) if n else v is not None
                for v in (median, p95)
            )
            or n
            and (median > p95 or (2 * better > n and median >= 0) or (2 * worse > n and median <= 0))
        ):
            raise ValueError("Invalid distribution of paired motion errors")
    return left, right


def attach(paths, ranked):
    """Make the same measured comparison visible from either final policy."""
    for path in paths:
        data = read(path)
        left, right = checked(data, ranked)
        if "recipe_pair" in left or "recipe_pair" in right:
            raise ValueError("Duplicate recipe comparison")
        view = {"profiles": data["profiles"], "seconds": [left["seconds"], right["seconds"]]}
        for row in (left, right):
            row["recipe_pair"] = view
    hardware = {"gpu", "memory_mib", "driver"}
    sections = {
        "training implementation": set(IMPLEMENTATION),
        "hardware or driver": hardware,
        "library or evaluation protocol": set(ENVIRONMENT) - hardware,
    }
    for (scope, method, recipe, seed), (manifest, left) in ranked.items():
        if recipe != "official" or seed not in RULES["formal_seeds"] or "recipe_pair" in left:
            continue
        other = ranked.get((scope, method, "budget30", seed))
        if other is None:
            continue
        a, b = _setup(manifest, left), _setup(*other)
        if a and b and (diff := _differences(a, b)):
            for row in (left, other[1]):
                row["recipe_mismatch"] = [name for name, keys in sections.items() if diff & keys]


def publish(args):
    from .dashboard import load_group

    ranked = {}
    panels = [load_group(path, ranked=ranked) for path in (args.official, args.budget30)]
    if tuple(p["recipe"] for p in panels) != RECIPES or panels[0]["scope"] != panels[1]["scope"]:
        raise ValueError("Supply official and Budget30 reports for one library")
    result = collect(ranked, panels[0]["scope"], args.method, args.seed, args.replays)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    return result
