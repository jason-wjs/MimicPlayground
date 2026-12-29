"""Pair each perturbed rollout with the same motion under nominal control."""

import hashlib
import json
import math

import numpy as np

from .catalog import for_scope
from .compare import IDENTITY, replay
from .sim import PROFILES

SCHEMA = "g1-paired-conditions-v1"
ERRORS = ("mpjpe_mm", "root_xy_cm")
SHIFTS = PROFILES[1:]


def dev_changes(rows):
    """Pair one dev policy at a time, including successful motions in both conditions."""
    failures = {p: {i for i, r in rows.items() if r[p]["failed"]} for p in PROFILES}
    baseline = failures["nominal"]
    changes = {}
    for p in SHIFTS:
        other = failures[p]
        ids = sorted(rows.keys() - baseline - other)
        values = {
            k: float(np.mean([rows[i][k]["mpjpe_mm"] for i in ids])) if ids else None for k in ("nominal", p)
        }
        changes[p] = {
            "lost": len(other - baseline),
            "recovered": len(baseline - other),
            "common_success": len(ids),
            "nominal_mpjpe_mm": values["nominal"],
            "mpjpe_mm": values[p],
        }
    return changes


def checked_dev(changes, profiles, n):
    """Validate both separate nominal comparisons before showing their aggregates."""
    if not isinstance(changes, dict) or set(changes) != set(SHIFTS):
        raise ValueError("Expected both dev conditions")
    nominal = profiles["nominal"]["failed"]
    for p, change in changes.items():
        if set(change) != {"common_success", "lost", "recovered", "nominal_mpjpe_mm", "mpjpe_mm"}:
            raise ValueError("Unexpected paired fields")
        lost, recovered, common = change["lost"], change["recovered"], change["common_success"]
        if (
            not _count(lost, n - nominal)
            or not _count(recovered, nominal)
            or not _count(common, n)
            or profiles[p]["failed"] != nominal + lost - recovered
            or common != n - nominal - lost
        ):
            raise ValueError("Dev transitions disagree with observed failures")
        for key in ("nominal_mpjpe_mm", "mpjpe_mm"):
            value = change[key]
            if (common and (not _finite(value) or value < 0)) or (not common and value is not None):
                raise ValueError("Invalid error on paired dev motions")
    return changes


def _stamp(manifest):
    # Bind every run, weight, policy, simulator and data digest to one release.
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _measure(path, name, manifest, common):
    summary, rows = replay(path)
    n = len(common)
    if (
        any(summary[k] != manifest[k] for k in IDENTITY)
        or summary["scope"] != manifest["scope"]
        or summary.get("split") != "full"
        or summary["policy_sha256"] != manifest["runs"][name]["policy_sha256"]
        or summary["count"] != n
        or set(summary["profiles"]) != set(PROFILES)
        or rows.keys() != set(range(n))
    ):
        raise ValueError("Different final policy, motion library or replay runtime")

    # Retain only dense metric arrays between policies. Rollout order can differ.
    failed, values = {}, {}
    for profile in PROFILES:
        failed[profile] = np.empty(n, dtype=bool)
        values[profile] = np.empty((n, len(ERRORS)))
        for i, row in rows.items():
            trial = row[profile]
            failed[profile][i] = trial["failed"]
            values[profile][i] = trial["mpjpe_mm"], trial["root_xy_cm"]
        common &= ~failed[profile]

    transitions = {"nominal": {}}
    for profile in SHIFTS:
        transitions[profile] = {
            "lost": int(np.count_nonzero(failed[profile] & ~failed["nominal"])),
            "recovered": int(np.count_nonzero(~failed[profile] & failed["nominal"])),
        }
    return transitions, values, {p: int(f.sum()) for p, f in failed.items()}


def _errors(target, values, common):
    """Every policy and condition in the release shares the same denominator."""
    for p in PROFILES:
        group = values[p][common]
        means = group.mean(axis=0).tolist() if len(group) else [None] * len(ERRORS)
        target[p].update(zip(ERRORS, means, strict=True))
        if p != "nominal":
            delta = group[:, 0] - values["nominal"][common, 0]
            target[p].update(
                worse=int(np.count_nonzero(delta > 0)) if len(group) else None,
                p95_delta_mm=float(np.percentile(delta, 95)) if len(group) else None,
            )


def _failure_key(profile):
    return "failed" if profile == "nominal" else f"{profile}_failed"


def collect(paths, manifest, points):
    spec = for_scope(manifest["scope"])
    if (
        not paths
        or paths.keys() != points.keys()
        or paths.keys() != manifest["runs"].keys()
        or manifest["clips"] != spec.clips
        or manifest["protocol"] != spec.protocol
    ):
        raise ValueError("Require a complete release for paired conditions")
    common = np.ones(spec.clips, dtype=bool)
    runs, values = {}, {}
    for name, path in sorted(paths.items()):
        runs[name], values[name], failed = _measure(path, name, manifest, common)
        if any(points[name][_failure_key(p)] != failed[p] for p in PROFILES):
            raise ValueError("Failure counts differ from the fixed-budget report")
    for name, target in runs.items():
        _errors(target, values[name], common)
    return checked(
        {
            "schema": SCHEMA,
            "manifest_sha256": _stamp(manifest),
            "common": int(common.sum()),
            "runs": runs,
        },
        manifest,
        points,
    )


def _finite(v):
    return type(v) in (float, int) and math.isfinite(v)


def _count(v, upper):
    return type(v) is int and 0 <= v <= upper


def checked(data, manifest, points):
    """Allow only bounded aggregate fields consistent with the ranked condition totals."""
    if (
        not manifest
        or set(data) != {"schema", "manifest_sha256", "common", "runs"}
        or data["schema"] != SCHEMA
        or data["manifest_sha256"] != _stamp(manifest)
        or data["runs"].keys() != points.keys()
        or data["runs"].keys() != manifest["runs"].keys()
    ):
        raise ValueError("Paired conditions do not match this release")
    n, common = manifest["clips"], data["common"]
    if not _count(common, n):
        raise ValueError("Invalid common completion count")
    max_excluded = 0
    for name, metrics in data["runs"].items():
        if set(metrics) != set(PROFILES):
            raise ValueError("Missing control condition")
        row = points[name]
        initial = row["failed"]
        max_excluded += initial
        for p, item in metrics.items():
            keys = set(ERRORS)
            if p in SHIFTS:
                keys.update(("lost", "recovered", "worse", "p95_delta_mm"))
            if set(item) != keys or any(
                (not _finite(item[k]) or item[k] < 0) if common else item[k] is not None for k in ERRORS
            ):
                raise ValueError("Invalid paired condition metrics")
            if p == "nominal":
                continue
            lost, recovered = item["lost"], item["recovered"]
            if (
                not _count(lost, n - initial)
                or not _count(recovered, initial)
                or initial - recovered + lost != row[_failure_key(p)]
                or common > n - initial - lost
            ):
                raise ValueError("Inconsistent change in failed motions")
            max_excluded += lost
            worse, delta = item["worse"], item["p95_delta_mm"]
            if common:
                if not _count(worse, common) or not _finite(delta):
                    raise ValueError("Invalid paired error changes")
            elif worse is not None or delta is not None:
                raise ValueError("No common trajectories for a paired change")
    if n - common > max_excluded:
        raise ValueError("Too few shared completions for these outcomes")
    return data
