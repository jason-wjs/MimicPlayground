"""Compare an earlier certified pass with the last save on their shared nominal successes."""

import math

import numpy as np

from . import boards, conditions, final_pairs
from .compare import IDENTITY, read
from .data import sha
from .nominations import _failure, selection_digest, valid_digest

HASHES = ("checkpoint_sha256", "policy_sha256")


def _eligible(points, speeds):
    return {
        name: when
        for name, last in points.items()
        if (when := speeds[name]["time_to_coverage_s"]) is not None and when < last["seconds"]
    }


def _capture(path, when, manifest):
    root = path.parents[2]
    info = read(root / "run.json")
    saves = boards.checkpoint_ledger(root, info["budget_s"])
    ck = next((s for s in saves if s["seconds"] == when), None)
    if ck is None or sha(root / "weights" / ck["file"]) != ck["sha256"]:
        raise ValueError("First pass differs from the timed checkpoint ledger")
    folder = root / "eval" / ck["file"]
    stage = "final" if (folder / "final/summary.json").is_file() else "nominal"
    summary, rows = boards.replay_evidence(folder, stage, ck, info)
    nominal = summary["profiles"]["nominal"]
    n = manifest["clips"]
    if (
        nominal["failed"]
        or any(summary[k] != manifest[k] for k in IDENTITY)
        or summary.get("ids_sha256") != selection_digest(range(n))
        or rows.keys() != set(range(n))
    ):
        raise ValueError("Expected a complete first pass on the same library and evaluator")
    stamp = {
        "seconds": when,
        "stage": stage,
        "checkpoint_sha256": ck["sha256"],
        "policy_sha256": summary["policy_sha256"],
        **{k: nominal[k] for k in conditions.ERRORS},
    }
    samples = np.empty((n, 3))
    for i, row in rows.items():
        trial = row["nominal"]
        samples[i] = trial["steps"], trial["mpjpe_mm"], trial["root_xy_cm"]
    return stamp, samples


def prepare(paths, manifest, points, speeds):
    """Keep only compact private arrays until the final replay of each run is read."""
    stamps, samples = {}, {}
    for name, when in _eligible(points, speeds).items():
        stamps[name], samples[name] = _capture(paths[name], when, manifest)
    if stamps:
        manifest["first_passes"] = stamps
    return samples


def verify(manifest, points, speeds):
    """Bind the earlier policy to the certificate and any overlapping frontier evidence."""
    if "first_passes" not in manifest:
        return
    expected = _eligible(points, speeds)
    stamps = manifest["first_passes"]
    if not expected or not isinstance(stamps, dict) or stamps.keys() != expected.keys():
        raise ValueError("Missing or extra first-pass evidence")
    for name, row in stamps.items():
        if (
            not isinstance(row, dict)
            or set(row) != {"seconds", "stage", *HASHES, *conditions.ERRORS}
            or type(row["seconds"]) not in (int, float)
            or row["seconds"] != expected[name]
            or row["stage"] not in ("nominal", "final")
            or not all(valid_digest(row[k]) for k in HASHES)
            or any(type(row[k]) not in (int, float) or not 0 <= row[k] < math.inf for k in conditions.ERRORS)
        ):
            raise ValueError("Invalid first-pass policy or timestamp")
        for proof in manifest["runs"][name].get("earlier_frontier", []):
            if proof["seconds"] == row["seconds"] and (
                row["stage"] != "final" or any(row[k] != proof[k] for k in HASHES)
            ):
                raise ValueError("First-pass export differs from the earlier frontier")


def match(first, summary, rows):
    """The successful early trials give the scheduled duration of every motion."""
    if summary.get("ids_sha256") != selection_digest(range(len(first))):
        raise ValueError("First and last policies used a different selection")
    for i, row in rows.items():
        _failure(row["nominal"], int(first[i, 0]))


def changes(first, failed, last):
    before = first[:, 1:]
    delta = last[~failed, 0] - before[~failed, 0]
    return conditions.changes(np.zeros_like(failed), failed, before, last) | final_pairs.motion_deltas(delta)


def check_changes(data, manifest, points):
    stamps = manifest["first_passes"]
    records = data["after_coverage"]
    if not isinstance(records, dict) or records.keys() != stamps.keys():
        raise ValueError("Expected one nominal comparison for every earlier certified pass")
    earlier = {(r["run"], r["seconds"]): r["profiles"]["nominal"] for r in data.get("earlier", [])}
    n = manifest["clips"]
    for name, change in records.items():
        early, last = stamps[name], points[name]
        final_pairs.validate_change("nominal", change, {"failed": 0, "count": n}, last)
        prior = earlier.get((name, early["seconds"]))
        if prior and any(change[k] != v for k, v in prior.items()):
            raise ValueError("Earlier frontier and first-pass comparisons disagree")
        if not last["failed"] and any(
            not math.isclose(change[k][i], row[k], rel_tol=1e-10)
            for i, row in enumerate((early, last))
            for k in conditions.ERRORS
        ):
            raise ValueError("Paired errors differ from the two complete nominal passes")
