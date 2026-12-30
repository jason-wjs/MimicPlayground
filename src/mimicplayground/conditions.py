"""Pair each perturbed rollout with the same motion under nominal control."""

import hashlib
import json
import math

import numpy as np

from . import method_pairs, pair_decisions, stress_overlap
from .catalog import for_scope
from .compare import IDENTITY, RULES, replay
from .sim import PROFILES

SCHEMA = "g1-paired-conditions-v1"
WITH_EARLIER = "g1-paired-conditions-v2"
WITH_REPEATS = "g1-paired-conditions-v3"
WITH_PAIRS = "g1-paired-conditions-v4"
WITH_DECISIONS = "g1-paired-conditions-v5"
ERRORS = method_pairs.ERRORS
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


def measure(path, policy, manifest, common, *, sample=None, first=None, planned=None, columns=None):
    if columns is None:
        summary, rows = replay(path)
    else:
        summary = columns.check(path)
        if planned is not None:
            raise ValueError("Use the ordinary replay reader for cross-library duration checks")
    n = len(common)
    if (
        any(summary[k] != manifest[k] for k in IDENTITY)
        or summary["scope"] != manifest["scope"]
        or summary.get("split") != "full"
        or summary["policy_sha256"] != policy
        or summary["count"] != n
        or set(summary["profiles"]) != set(PROFILES)
        or columns is None
        and rows.keys() != set(range(n))
    ):
        raise ValueError("Different policy, motion library or replay runtime")

    # Retain only dense metric arrays between policies. Rollout order can differ.
    if planned is not None and (
        len(planned) != n
        or any(
            trial["steps"] > planned[i]
            or not math.isclose(trial["progress"], trial["steps"] / planned[i], rel_tol=1e-12)
            for i, row in rows.items()
            for trial in row.values()
        )
    ):
        raise ValueError("Different motion duration between evaluation libraries")
    if columns is None:
        if first is not None:
            from .after_coverage import match

            match(first, summary, rows)
        if sample is not None:
            sample.update(pair_decisions.sample(rows))
        failed, values = {}, {}
        for profile in PROFILES:
            failed[profile] = np.empty(n, dtype=bool)
            values[profile] = np.empty((n, len(ERRORS)))
            for i, row in rows.items():
                trial = row[profile]
                failed[profile][i] = trial["failed"]
                values[profile][i] = trial["mpjpe_mm"], trial["root_xy_cm"]
    else:
        if first is not None:
            columns.match_first(first)
        if sample is not None:
            sample.update({k: columns.profiles["nominal"][k] for k in ("steps", *pair_decisions.FIELDS)})
        failed = {p: d["failed"] for p, d in columns.profiles.items()}
        values = {p: np.column_stack([d[k] for k in ERRORS]) for p, d in columns.profiles.items()}
    for profile in PROFILES:
        common &= ~failed[profile]

    transitions = {"nominal": {}}
    for profile in SHIFTS:
        transitions[profile] = {
            "lost": int(np.count_nonzero(failed[profile] & ~failed["nominal"])),
            "recovered": int(np.count_nonzero(~failed[profile] & failed["nominal"])),
        }
    return transitions, values, failed, summary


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


def _earlier(manifest, points, frontier):
    """Resolve each earlier point by run and observer time. Never use row order."""
    records = {
        (name, item["seconds"]): item
        for name, source in manifest["runs"].items()
        for item in source.get("earlier_frontier", [])
    }
    for point in frontier:
        name, seconds = point["run"], point["seconds"]
        if seconds == points[name]["seconds"]:
            continue
        source = records.pop((name, seconds), None)
        if source is None or not 0 < seconds < points[name]["seconds"] or point["failed"] != 0:
            raise ValueError("Earlier save differs from frontier provenance")
        yield point, source["policy_sha256"]
    if records:
        raise ValueError("Missing earlier frontier saves")


def changes(before, after, left, right):
    """Compare one pair of checkpoints within one condition."""
    mask = ~(before | after)
    common = int(mask.sum())
    means = [
        values[mask].mean(axis=0).tolist() if common else [None] * len(ERRORS) for values in (left, right)
    ]
    return {
        "lost": int(np.count_nonzero(~before & after)),
        "recovered": int(np.count_nonzero(before & ~after)),
        "common": common,
        **{key: [a, b] for key, a, b in zip(ERRORS, *means, strict=True)},
    }


def _seed_groups(points):
    """Only use a complete set of formal seeds for a method in this recipe."""
    seeds = RULES["formal_seeds"]
    groups = {}
    for name, row in points.items():
        seed = row.get("seed")
        if seed not in seeds:
            continue
        group = groups.setdefault(row["method"], {})
        if seed in group or type(seed) is not int:
            raise ValueError("Expected distinct formal seeds per method")
        group[seed] = name
    return {
        method: [runs[s] for s in seeds] for method, runs in sorted(groups.items()) if len(runs) == len(seeds)
    }


def _repeat_profile(names, profile, failed, values):
    # In bin k, bit i is set if the i-th policy failed. Keep only the counts.
    pattern = method_pairs.failure_pattern(names, profile, failed)
    bins = np.bincount(pattern, minlength=2 ** len(names)).tolist()
    median = p95 = None
    if bins[0]:
        positions = np.stack([values[name][profile][pattern == 0, 0] for name in names])
        median, p95 = np.percentile(np.ptp(positions, axis=0), [50, 95]).tolist()
    return {"failure_patterns": bins, "median_span_mm": median, "p95_span_mm": p95}


def _check_repeats(data, points, n, common):
    groups = _seed_groups(points)
    if not groups or not isinstance(data, dict) or data.keys() != groups.keys():
        raise ValueError("Expected all complete seed groups")
    for method, names in groups.items():
        study = data[method]
        if (
            not isinstance(study, dict)
            or set(study) != {"runs", "profiles"}
            or study["runs"] != names
            or not isinstance(study["profiles"], dict)
            or set(study["profiles"]) != set(PROFILES)
        ):
            raise ValueError("Seed comparison differs from the ranked policies")
        for p, row in study["profiles"].items():
            if not isinstance(row, dict) or set(row) != {"failure_patterns", "median_span_mm", "p95_span_mm"}:
                raise ValueError("Unexpected repeatability fields")
            bins = row["failure_patterns"]
            if (
                not isinstance(bins, list)
                or len(bins) != 2 ** len(names)
                or not all(_count(v, n) for v in bins)
                or sum(bins) != n
                or bins[0] < common
            ):
                raise ValueError("Invalid failure pattern counts")
            for i, name in enumerate(names):
                failed = sum(count for k, count in enumerate(bins) if k & (1 << i))
                if failed != points[name][_failure_key(p)]:
                    raise ValueError("Failure pattern disagrees with a seed total")
            median, high = row["median_span_mm"], row["p95_span_mm"]
            if bins[0]:
                if not _finite(median) or not _finite(high) or not 0 <= median <= high:
                    raise ValueError("Invalid MPJPE range across seeds")
            elif median is not None or high is not None:
                raise ValueError("MPJPE range requires shared successes")


def collect(
    paths,
    manifest,
    points,
    *,
    frontier=(),
    include_decisions=False,
    first_passes=None,
    include_stress=False,
    finals=None,
):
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
    runs, values, failed = {}, {}, {}
    groups = _seed_groups(points)
    need_samples = include_decisions and len(groups) >= 2
    samples = {name: {} for names in groups.values() for name in names} if need_samples else {}
    after = {}
    for name, path in sorted(paths.items()):
        policy = manifest["runs"][name]["policy_sha256"]
        options = {"sample": samples[name]} if name in samples else {}
        if finals is not None:
            options["columns"] = finals[path]
        if first_passes and name in first_passes:
            options["first"] = first_passes[name]
        runs[name], values[name], failed[name], _ = measure(path, policy, manifest, common, **options)
        if "first" in options:
            from . import after_coverage

            after[name] = after_coverage.changes(
                options["first"], failed[name]["nominal"], values[name]["nominal"]
            )
        if any(points[name][_failure_key(p)] != failed[name][p].sum() for p in PROFILES):
            raise ValueError("Failure counts differ from the fixed-budget report")
    for name, target in runs.items():
        _errors(target, values[name], common)
    earlier = []
    for row, policy in _earlier(manifest, points, frontier):
        name = row["run"]
        path = paths[name].parent.parent / row["file"] / "final"
        _, left, before, _ = measure(path, policy, manifest, np.ones_like(common))
        if any(row[_failure_key(p)] != before[p].sum() for p in PROFILES):
            raise ValueError("Failure counts differ from the earlier frontier entry")
        profiles = {p: changes(before[p], failed[name][p], left[p], values[name][p]) for p in PROFILES}
        earlier.append({"run": name, "seconds": row["seconds"], "profiles": profiles})
    repeats = {
        method: {
            "runs": names,
            "profiles": {p: _repeat_profile(names, p, failed, values) for p in PROFILES},
        }
        for method, names in groups.items()
    }
    pairs = method_pairs.collect(repeats, failed, values)
    schema = WITH_REPEATS if repeats else WITH_EARLIER if earlier else SCHEMA
    if pairs:
        schema = WITH_DECISIONS if samples else WITH_PAIRS
    inputs = pair_decisions.collect(pairs, repeats, failed, samples) if samples else []
    stress = stress_overlap.collect(groups, failed) if include_stress else {}
    return checked(
        {
            "schema": schema,
            **({"after_coverage": after} if after else {}),
            **({"decision_inputs": inputs} if inputs else {}),
            **({"method_pairs": pairs} if pairs else {}),
            **({"repeatability": repeats} if repeats else {}),
            **({"stress_overlap": stress} if stress else {}),
            **({"earlier": earlier} if earlier else {}),
            "manifest_sha256": _stamp(manifest),
            "common": int(common.sum()),
            "runs": runs,
        },
        manifest,
        points,
        frontier=frontier,
    )


def _finite(v):
    return type(v) in (float, int) and math.isfinite(v)


def _count(v, upper):
    return type(v) is int and 0 <= v <= upper


def _check_changes(records, manifest, points, frontier):
    n = manifest["clips"]
    expected = {(row["run"], row["seconds"]): row for row, _ in _earlier(manifest, points, frontier)}
    if not expected or not isinstance(records, list) or len(records) != len(expected):
        raise ValueError("Expected one change record per earlier checkpoint")
    for record in records:
        if (
            not isinstance(record, dict)
            or set(record) != {"run", "seconds", "profiles"}
            or not isinstance(record["run"], str)
            or not _finite(record["seconds"])
            or not isinstance(record["profiles"], dict)
            or set(record["profiles"]) != set(PROFILES)
        ):
            raise ValueError("Invalid earlier checkpoint comparison")
        name = record["run"]
        early = expected.pop((name, record["seconds"]), None)
        if early is None:
            raise ValueError("Unknown or duplicate earlier checkpoint")
        for profile, change in record["profiles"].items():
            check_change(profile, change, early, points[name], n)


def check_change(profile, change, early, last, n):
    """Validate switches and shared-success errors against two full replays."""
    if not isinstance(change, dict) or set(change) != {"lost", "recovered", "common", *ERRORS}:
        raise ValueError("Unexpected checkpoint metrics")
    key = _failure_key(profile)
    start = early[key]
    common, lost, recovered = change["common"], change["lost"], change["recovered"]
    if (
        not _count(lost, n - start)
        or not _count(recovered, start)
        or not _count(common, n)
        or common != n - start - lost
        or last[key] != start + lost - recovered
    ):
        raise ValueError("Checkpoint transitions disagree with the full replay")
    for key in ERRORS:
        pair = change[key]
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any((not _finite(v) or v < 0) if common else v is not None for v in pair)
        ):
            raise ValueError("Invalid checkpoint errors on shared motions")


def checked(data, manifest, points, *, frontier=()):
    """Allow only bounded aggregate fields consistent with the ranked condition totals."""
    has_decisions = data.get("schema") == WITH_DECISIONS
    has_pairs = has_decisions or data.get("schema") == WITH_PAIRS
    has_repeats = has_pairs or data.get("schema") == WITH_REPEATS
    has_earlier = data.get("schema") == WITH_EARLIER or (
        has_repeats and manifest and any(v.get("earlier_frontier") for v in manifest["runs"].values())
    )
    fields = {"schema", "manifest_sha256", "common", "runs"}
    if manifest and "first_passes" in manifest:
        fields.add("after_coverage")
    if has_decisions:
        fields.add("decision_inputs")
    if has_pairs:
        fields.add("method_pairs")
    if has_repeats:
        fields.add("repeatability")
        if "stress_overlap" in data:
            fields.add("stress_overlap")
    if has_earlier:
        fields.add("earlier")
    if (
        not manifest
        or set(data) != fields
        or data["schema"] not in (SCHEMA, WITH_EARLIER, WITH_REPEATS, WITH_PAIRS, WITH_DECISIONS)
        or data["manifest_sha256"] != _stamp(manifest)
        or data["runs"].keys() != points.keys()
        or data["runs"].keys() != manifest["runs"].keys()
    ):
        raise ValueError("Paired conditions do not match this release")
    if has_earlier:
        _check_changes(data["earlier"], manifest, points, frontier)
    if "after_coverage" in fields:
        from .after_coverage import check_changes

        check_changes(data, manifest, points)
    n, common = manifest["clips"], data["common"]
    if not _count(common, n):
        raise ValueError("Invalid common completion count")
    if has_repeats:
        _check_repeats(data["repeatability"], points, n, common)
    if has_pairs:
        method_pairs.check(data["method_pairs"], data["repeatability"], n, common)
    if has_decisions:
        pair_decisions.check(data["decision_inputs"], data["method_pairs"], points)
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
    if "stress_overlap" in fields:
        stress_overlap.check(data, n)
    return data
