"""Check consecutive public cohorts without conflating new evidence with changed results."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory

from .boards import dominates
from .release_check import verified_cohort
from .sim import PROFILES


def check_milestone(previous, current):
    """A pass at an observed time stays an upper bound, even when the first pass is unknown."""
    if previous["status"] != "unresolved":
        if previous != current:
            raise ValueError("A resolved milestone changed")
    elif (prior := previous.get("observed_s")) is not None and (
        current.get("observed_s") is None or current["observed_s"] > prior
    ):
        raise ValueError("An observed milestone was lost")


def check_history(previous, current):
    """The same saves can gain measurements or tighter failure bounds."""
    if len(previous) != len(current):
        raise ValueError("Different checkpoint history")
    for a, b in zip(previous, current, strict=True):
        old = a.get("nominal_metrics") or a["metrics"] or {}
        new = b.get("nominal_metrics") or b["metrics"] or {}
        if (
            a["seconds"] != b["seconds"]
            or a["failure_floor"] > b["failure_floor"]
            or a["full_nominal"]
            and (not b["full_nominal"] or a["failure_floor"] != b["failure_floor"])
            or a["metrics"] is not None
            and a["metrics"] != b["metrics"]
            or not old.items() <= new.items()
        ):
            raise ValueError("Conflicting checkpoint history")


def _speed_updates(before, after):
    updates = []
    new = {r["run"]: r for r in after}
    for row in before:
        run = row["run"]
        candidate = new[run]
        if row.get("time_to_coverage_s") and row.get("resolution_s") != candidate.get("resolution_s"):
            raise ValueError(f"Changed checkpoint interval for {run}")
        if row.get("time_to_quality_s") and row["time_to_quality_s"] != candidate.get("time_to_quality_s"):
            raise ValueError(f"Changed time to quality for {run}")
        if proof := row.get("quality"):
            if not (updated := candidate.get("quality")):
                raise ValueError(f"Missing quality history for {run}")
            check_history(proof["checks"], updated["checks"])
            fields = ("status", "seconds", "observed_s")
            check_milestone(*({k: p[k] for k in fields} for p in (proof, updated)))
        screen = {p["seconds"]: p for p in candidate["screen"]}
        if any(screen.get(p["seconds"]) != p for p in row["screen"]):
            raise ValueError(f"Lost or changed screening results for {run}")
        old = row["milestones"]
        marks = candidate["milestones"]
        if old.keys() - marks.keys():
            raise ValueError(f"Missing milestone for {run}")
        for level, mark in marks.items():
            if level in old:
                check_milestone(old[level], mark)
            if old.get(level) != mark:
                updates.append({"run": run, "target": level, "before": old.get(level), "after": mark})
    return updates


def frontier_changes(before, after):
    """Every displaced policy needs a surviving point better on the full set of objectives."""

    def points(rows):
        return {(r["run"], r["seconds"]): r for r in rows}

    def label(key):
        return {"run": key[0], "seconds": key[1]}

    old, new = points(before), points(after)
    for key in old.keys() & new.keys():
        if old[key] != new[key]:
            raise ValueError(f"Changed retained frontier result for {key}")
    lost = []
    for key in sorted(old.keys() - new.keys()):
        better = [label(k) for k in sorted(new) if dominates(new[k], old[key])]
        if not better:
            raise ValueError(f"No surviving policy dominates {key}")
        lost.append(label(key) | {"dominated_by": better})
    return [label(k) for k in sorted(new.keys() - old.keys())], lost


def _preserved(old, new, label):
    for key, value in old.items():
        if new.get(key) != value:
            raise ValueError(f"Changed or missing {label} for {key}")


def common_shift(before, after, added_failures):
    """Bound sample loss by the sum of failures in the new policies across all conditions."""
    if not before:
        return None
    if not after or not 0 <= before["common"] - after["common"] <= added_failures:
        raise ValueError("Inconsistent common motion count")
    _preserved(before.get("repeatability", {}), after.get("repeatability", {}), "seed outcomes")
    _preserved(before.get("stress_overlap", {}), after.get("stress_overlap", {}), "stress outcomes")
    _preserved(before.get("after_coverage", {}), after.get("after_coverage", {}), "first-pass comparison")
    for key in ("method_pairs", "decision_inputs"):
        old, new = ({tuple(p["methods"]): p for p in c.get(key, [])} for c in (before, after))
        _preserved(old, new, key)
    shifts = []
    for run, old in before["runs"].items():
        new = after["runs"][run]
        if before["common"] == after["common"] and old != new:
            raise ValueError(f"Changed results on an unchanged common set for {run}")
        if any(old[p][k] != new[p][k] for p in ("delay20", "dr") for k in ("lost", "recovered")):
            raise ValueError(f"Changed paired outcomes for {run}")
        if after["common"]:
            for profile in PROFILES:
                for field in ("mpjpe_mm", "root_xy_cm"):
                    a = old[profile][field] * before["common"]
                    b = new[profile][field] * after["common"]
                    if b > a and not math.isclose(a, b, rel_tol=1e-10):
                        raise ValueError(f"Increased error sum on a subset for {run}")
            shifts.append(abs(new["nominal"]["mpjpe_mm"] - old["nominal"]["mpjpe_mm"]))
    return max(shifts, default=None)


def _record(manifest):
    return {
        k: v for k, v in manifest.items() if k not in ("runs", "first_passes", "frontier_schema", "baseline")
    }


def _load(path):
    with TemporaryDirectory() as tmp:
        return verified_cohort(path, Path(tmp), {})


def _paired_samples(cohort):
    return {
        (method, seed["seed"]): seed["profiles"]
        for method, row in cohort.pairs.items()
        for seed in row["seeds"]
    }


def check(previous, current):
    left, right = _load(previous), _load(current)
    before, after = left.group, right.group
    original, candidate = left.manifest, right.manifest
    if (
        before["cohort"] != after["cohort"]
        or _record(original) != _record(candidate)
        or original["baseline"] is not None
        and original["baseline"] != candidate["baseline"]
    ):
        raise ValueError("Different cohort, recipe, protocol, baseline or evaluation setup")
    old, new = ({r["run"]: r for r in g.data["fixed_budget"]} for g in (left, right))
    if removed := sorted(old.keys() - new.keys()):
        raise ValueError(f"Runs were removed: {removed}")
    _preserved(old, new, "fixed-budget result")
    _preserved(_paired_samples(left), _paired_samples(right), "paired outcomes")
    for key in old:
        a, b = original["runs"][key], candidate["runs"][key]
        for field in (a.keys() | b.keys()) - {"earlier_frontier"}:
            if a.get(field) != b.get(field):
                raise ValueError(f"Changed {field} for {key}")
        earlier = {p["seconds"]: p for p in a.get("earlier_frontier", [])}
        for point in b.get("earlier_frontier", []):
            if point["seconds"] in earlier and point != earlier[point["seconds"]]:
                raise ValueError(f"Changed earlier policy identity for {key}")
    for key, point in original.get("first_passes", {}).items():
        current_pass = candidate.get("first_passes", {}).get(key, {})
        if any(current_pass.get(k) != point[k] for k in ("seconds", "checkpoint_sha256", "policy_sha256")):
            raise ValueError(f"Changed first coverage policy for {key}")
    added = sorted(new.keys() - old.keys())
    upper = sum(new[r][k] for r in added for k in ("failed", "delay20_failed", "dr_failed"))
    first, last = before.get("conditions", {}), after.get("conditions", {})
    shift = common_shift(first, last, upper)
    entered, displaced = frontier_changes(left.data["pareto"], right.data["pareto"])
    return {
        "scope": after["scope"],
        "recipe": after["recipe"],
        "cohort": after["cohort"],
        "retained_runs": len(old),
        "added_runs": added,
        "coverage_updates": _speed_updates(before["speed"], after["speed"]),
        "frontier_added": entered,
        "frontier_displaced": displaced,
        "common_before": first.get("common"),
        "common_after": last.get("common"),
        "max_common_mpjpe_shift_mm": shift,
    }
