"""Check published P95s and count the same motion's paired outcomes across seeds."""

import argparse
import json
from pathlib import Path

import numpy as np

from mimicplayground import dashboard, final_pairs, nominal_progress, recipe_strata
from mimicplayground.compare import RULES, read
from tools.earlier_references import checked_replay

SEEDS = RULES["formal_seeds"]


def measure(failed, values, groups, seeds):
    """Inputs are ordered by seed, then candidate and baseline, then global motion ID."""
    if (
        failed.shape != values.shape
        or failed.shape != (len(SEEDS), 2, len(groups))
        or failed.dtype.kind != "b"
        or groups.ndim != 1
        or groups.dtype.kind not in "iu"
        or (groups < 0).any()
        or (groups >= len(recipe_strata.DURATION) * len(recipe_strata.HEIGHT)).any()
        or not np.isfinite(values).all()
        or (values < 0).any()
        or [r["seed"] for r in seeds] != SEEDS
    ):
        raise ValueError("Invalid paired error inputs")
    pairs = []
    for i, row in enumerate(seeds):
        nominal = row["profiles"]["nominal"]
        keep = ~failed[i].any(axis=0)
        n = int(keep.sum())
        if not n or n != nominal["common_success"]:
            raise ValueError("Different paired completion count")
        p95 = np.percentile(values[i][:, keep], 95, axis=1)
        if any(
            p95[j] != nominal["paired"][k]["p95_mpjpe_mm"] for j, k in enumerate(("candidate", "baseline"))
        ):
            raise ValueError("Paired P95 differs from the published result")
        pairs.append({"seed": row["seed"], "common": n, "p95_mm": p95.tolist()})
    common = ~failed.any(axis=(0, 1))

    def counts(threshold):
        # A two-bit code per seed keeps opposite changes on different seeds distinct.
        high = values[:, :, common] > threshold
        outcome = high[:, 0].astype(int) + 2 * high[:, 1]
        rows = np.column_stack([groups[common].astype(int), outcome.T])
        unique, weights = np.unique(rows, axis=0, return_counts=True)
        return np.column_stack([unique, weights]).tolist()

    cutoffs = np.array([p["p95_mm"][1] for p in pairs])[:, None, None]
    return {
        "clips": len(common),
        "common": int(common.sum()),
        "pairs": pairs,
        "p95": counts(cutoffs),
        "fixed25": counts(25.0),
    }


def collect(report, store, candidate, runs, *, target=False):
    ranked = {}
    group = dashboard.load_group(report, ranked=ranked)
    baseline, recipe, scope = (group[k] for k in ("baseline", "recipe", "scope"))
    if not baseline or baseline == candidate or group["cohort"] != "comparison":
        raise ValueError("Select a different candidate and a paired formal baseline")
    names = [candidate, baseline]
    keys = [(scope, method, recipe, seed) for seed in SEEDS for method in names]
    policies, digest, _ = final_pairs.resolve(ranked, keys)
    seeds = read(report.with_suffix("") / "paired.json")[candidate]["seeds"]
    identity, bounds = nominal_progress.selection(store, "full", False)
    lengths = {i: end - start - 1 for i, start, end, _ in bounds}
    del bounds
    methods, failed, values = {}, [], []
    for policy, root in zip(policies, runs, strict=True):
        last = read(root / "checkpoints.json")[-1]
        if last["sha256"] != policy[2]["checkpoint_sha256"]:
            raise ValueError("Last checkpoint does not match the selected seed and method")
        path = root / "eval" / last["file"] / "final"
        _, flags, measurements = checked_replay(path, policy, False, identity, lengths, methods)
        failed.append(flags)
        values.append(measurements[:, 0])
    shape = (len(SEEDS), 2, len(lengths))
    flags = np.asarray(failed).reshape(shape)
    errors = np.asarray(values).reshape(shape)
    bands = recipe_strata.groups(store, policies[0][0])
    result = measure(flags, errors, bands, seeds)
    (pair,) = (p for p in group["conditions"]["method_pairs"] if set(p["methods"]) == set(names))
    if pair["profiles"]["nominal"]["failures"][0][0] != result["common"]:
        raise ValueError("Inconsistent six-policy population")
    data = {
        "schema": "g1-pose-tail-v1",
        "diagnostic_only": True,
        "methods": names,
        "scope": scope,
        "recipe": recipe,
        "policies_sha256": digest,
        **result,
    }
    if not target:
        return data
    from tools import pose_target

    if data != read(report.with_name(report.stem + "-pose-tail.json")):
        raise ValueError("The reconstructed pose tail differs from the published diagnostic")
    return {
        "schema": "g1-pose-target-v1",
        "diagnostic_only": True,
        "methods": names,
        "scope": scope,
        "recipe": recipe,
        "policies_sha256": digest,
        "rows": pose_target.measure(flags, errors, bands),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument(
        "--target",
        action="store_true",
        help="Test hypothetical reductions after reproducing the paired pose tail",
    )
    parser.add_argument(
        "--pair",
        nargs=2,
        type=Path,
        action="append",
        required=True,
        metavar=("CANDIDATE", "BASELINE"),
        help="Final run directories in seed order",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = collect(
        args.report, args.store, args.candidate, [p for pair in args.pair for p in pair], target=args.target
    )
    output = json.dumps(result, indent=2, allow_nan=False)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as stream:
        stream.write(output + "\n")
    counts = (
        {"paired_completions": [row["common"] for row in result["rows"]]}
        if args.target
        else {"common": result["common"]}
    )
    print(json.dumps({"recipe": result["recipe"], **counts}))


if __name__ == "__main__":
    main()
