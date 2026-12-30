"""Measure consistent changes on the same motions for two trackers after their first complete passes."""

import argparse
import json
from pathlib import Path

import numpy as np

from mimicplayground import dashboard, final_pairs, nominal_progress, recipe_strata
from mimicplayground.compare import RULES, read
from mimicplayground.recipe_consistency import MINIMUM_MM
from tools.earlier_references import checked_replay


def summarize(failed, values, indices=None):
    """Use one common success set over both methods, three seeds and both checkpoints."""
    if failed.shape[:3] != (2, 3, 2) or failed[:, :, 0].any():
        raise ValueError("Each tracker needs three complete first passes and three final saves")
    keep = ~failed.any(axis=(0, 1, 2))
    active = values[:, :, :, keep, :]
    deltas = active[:, :, 1, :, 0] - active[:, :, 0, :, 0]
    # From a consistent reduction of at least 5 mm to an increase of at least 5 mm.
    # Zero includes mixed signs, ties and changes smaller than 1 mm in any seed.
    lo, hi = deltas.min(axis=1), deltas.max(axis=1)
    half = len(MINIMUM_MM)
    a, b = half + np.digitize(lo, MINIMUM_MM) - np.digitize(-hi, MINIMUM_MM)
    size = 2 * half + 1
    bins = np.bincount(a * size + b, minlength=size**2).reshape(size, size)
    means = None
    if keep.any():
        means = [
            {"mpjpe_mm": group[:, :, 0].tolist(), "root_xy_cm": group[:, :, 1].tolist()}
            for group in active.mean(axis=3)
        ]
    result = {"clips": len(keep), "common": int(keep.sum()), "bins": bins.tolist(), "means": means}
    if indices is not None:
        count = len(recipe_strata.DURATION) * len(recipe_strata.HEIGHT)
        if (
            indices.shape != keep.shape
            or indices.dtype.kind not in "iu"
            or (indices < 0).any()
            or (indices >= count).any()
        ):
            raise ValueError("Inconsistent duration and height indices")
        cells = np.bincount(indices[keep].astype(int) * size**2 + a * size + b, minlength=count * size**2)
        result["duration_height"] = [
            {"clips": int(n), "bins": table.tolist()}
            for n, table in zip(
                np.bincount(indices.astype(int), minlength=count),
                cells.reshape(count, size, size),
                strict=True,
            )
        ]
    return result


def collect(report, store, roots, *, by_start=False):
    ranked = {}
    group = dashboard.load_group(report, ranked=ranked)
    scope, recipe = group["scope"], group["recipe"]
    runs = {}
    for run in roots:
        info = read(run / "run.json")
        key = info["method"], info["seed"]
        if key in runs or (info["scope"], info["recipe"]) != (scope, recipe):
            raise ValueError("Duplicate training seed or different dataset or recipe")
        runs[key] = run
    names = list(dict.fromkeys(m for m, _ in runs))
    keys = [(scope, m, recipe, seed) for m in names for seed in RULES["formal_seeds"]]
    if len(names) != 2 or set(runs) != {(m, s) for _, m, _, s in keys}:
        raise ValueError("Supply two trackers with all formal seeds")
    policies, digest, _ = final_pairs.resolve(ranked, keys)
    identity, bounds = nominal_progress.selection(store, "full", False)
    lengths = {i: end - start - 1 for i, start, end, _ in bounds}
    del bounds
    stamps, failed, measured, methods = [], [], [], {}
    for manifest, row, source in policies:
        proof = manifest.get("first_passes", {}).get(row["run"])
        if not proof:
            raise ValueError("A certified first pass before the final save is required")
        run = runs[row["method"], row["seed"]]
        saves = read(run / "checkpoints.json")
        candidates = [
            s for s in saves if s["sha256"] == proof["checkpoint_sha256"] and s["seconds"] == proof["seconds"]
        ]
        if len(candidates) != 1 or saves[-1]["sha256"] != source["checkpoint_sha256"]:
            raise ValueError("The private ledger does not match the released saves")
        pair = []
        for index, (ck, stage) in enumerate(((candidates[0], proof["stage"]), (saves[-1], "final"))):
            path = run / "eval" / ck["file"] / stage
            stamp, flags, errors = checked_replay(
                path, (manifest, row, source), index == 0, identity, lengths, methods
            )
            pair.append(stamp)
            failed.append(flags)
            measured.append(errors)
        stamps.append(pair)
    shape = (2, len(RULES["formal_seeds"]), 2, len(lengths))
    return {
        "schema": "g1-shared-gains-v1",
        "diagnostic_only": True,
        "scope": scope,
        "recipe": recipe,
        "methods": names,
        "policies_sha256": digest,
        "series": [stamps[:3], stamps[3:]],
        "minimum_mm": list(MINIMUM_MM),
        **summarize(
            np.asarray(failed).reshape(shape),
            np.asarray(measured).reshape((*shape, 2)),
            recipe_strata.groups(store, policies[0][0]) if by_start else None,
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument(
        "--by-start", action="store_true", help="Also group by duration and initial pelvis height"
    )
    parser.add_argument("runs", type=Path, nargs=6)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = collect(args.report, args.store, args.runs, by_start=args.by_start)
    encoded = json.dumps(data, indent=2, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        stream.write(encoded + "\n")
    print(json.dumps({"methods": data["methods"], "common": data["common"]}))


if __name__ == "__main__":
    main()
