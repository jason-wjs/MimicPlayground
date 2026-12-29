"""Verify two independently trained final policies and compare their overlapping motions."""

import json
import math
from hashlib import sha256

import numpy as np

from . import conditions
from .catalog import FULL
from .compare import IDENTITY, RULES
from .nominations import selection_digest, valid_digest
from .sim import PROFILES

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


def setup(manifest, row):
    source = manifest["runs"][row["run"]]
    if (
        not all(k in manifest for k in ENVIRONMENT)
        or not source.get("upstream")
        or not valid_digest(source.get("adapter_sha256"))
    ):
        return None
    return {k: manifest[k] for k in ENVIRONMENT} | {k: source.get(k) for k in IMPLEMENTATION}


def resolve(ranked, keys):
    """Bind a pair to two eligible final saves, independent of the rest of either report."""
    pair, stamps = [], []
    for key in keys:
        scope, method, recipe, seed = key
        if (
            type(seed) is not int
            or seed not in RULES["formal_seeds"]
            or not all(isinstance(v, str) for v in (scope, method, recipe))
        ):
            raise ValueError("Expected a formal method, recipe and seed")
        if key not in ranked:
            raise ValueError("Missing a full result for this seed")
        manifest, row = ranked[key]
        source = manifest["runs"][row["run"]]
        config = setup(manifest, row)
        if config is None:
            raise ValueError("Incomplete recipe provenance")
        if (
            not all(valid_digest(source.get(k)) for k in ("checkpoint_sha256", "policy_sha256"))
            or (manifest["scope"], row["method"], row["recipe"], row["seed"]) != key
            or manifest["recipe"] != recipe
            or row["count"] != manifest["clips"]
        ):
            raise ValueError("Different training implementation, library, hardware or evaluation protocol")
        pair.append((manifest, row, source))
        stamps.append(
            {
                "setup": config,
                "recipe": recipe,
                "method": method,
                "seed": seed,
                "seconds": row["seconds"],
                "checkpoint": source["checkpoint_sha256"],
                "policy": source["policy_sha256"],
            }
        )
    digest = sha256(json.dumps(stamps, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return pair, digest, [s["setup"] for s in stamps]


def motion_deltas(delta):
    return {
        "better": int(np.count_nonzero(delta < 0)),
        "worse": int(np.count_nonzero(delta > 0)),
        "median_delta_mm": float(np.median(delta)) if len(delta) else None,
        "p95_delta_mm": float(np.percentile(delta, 95)) if len(delta) else None,
    }


def measure(paths, pair, *, planned=None):
    """Release the raw rows of each replay before loading the next one."""
    trials = []
    for path, (manifest, row, source) in zip(paths, pair, strict=True):
        n = manifest["clips"]
        _, values, failures, summary = conditions.measure(
            path, source["policy_sha256"], manifest, np.ones(n, dtype=bool), planned=planned
        )
        if (
            summary.get("ids_sha256") != selection_digest(range(n))
            or manifest["scope"] == FULL.scope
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
    return trials


def changes(trials):
    (left, before), (right, after) = trials
    profiles = {}
    for p in PROFILES:
        n = len(before[p])
        old, new = before[p], after[p][:n]
        a, b = left[p], right[p][:n]
        shared = ~(old | new)
        delta = b[shared, 0] - a[shared, 0]
        profiles[p] = conditions.changes(old, new, a, b) | motion_deltas(delta)
    return profiles


def validate(profiles, left, right):
    if not isinstance(profiles, dict) or set(profiles) != set(PROFILES):
        raise ValueError("Expected all three conditions")
    for profile, change in profiles.items():
        validate_change(profile, change, left, right)


def validate_change(profile, change, left, right):
    """Validate paired metrics and the distribution of signed MPJPE changes."""
    if not isinstance(change, dict) or not EXTRA <= change.keys():
        raise ValueError("Missing per-motion change metrics")
    conditions.check_change(
        profile, {k: v for k, v in change.items() if k not in EXTRA}, left, right, left["count"]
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
