"""Test whether nominal changes persist against two earlier policies at each formal seed."""

import argparse
import json
from pathlib import Path

import numpy as np

from mimicplayground import dashboard, nominal_progress, recipe_consistency, recipe_strata
from mimicplayground.catalog import BONES
from mimicplayground.compare import IDENTITY, RULES, read


def summarize(failed, values, indices):
    """The axes are seed, policy (Official, first pass, last), motion and metric."""
    common = ~failed.any(axis=(0, 1))
    result = {"common": int(common.sum())}
    deltas = values[:, 2:3] - values[:, :2]
    low, high = deltas.min(axis=(0, 1)), deltas.max(axis=(0, 1))
    for i, key in enumerate(("official", "first_pass")):
        eligible = ~failed[:, [i, 2]].any(axis=(0, 1))
        change = deltas[:, i, :, 0]
        result[key] = {
            "common": int(eligible.sum()),
            "minimum_mm": {
                str(k): [
                    int((eligible & (change <= -k).all(axis=0)).sum()),
                    int((eligible & (change >= k).all(axis=0)).sum()),
                ]
                for k in recipe_consistency.MINIMUM_MM
            },
        }
    result["both"] = {
        str(k): [int((common & (high[:, 0] <= -k)).sum()), int((common & (low[:, 0] >= k)).sum())]
        for k in recipe_consistency.MINIMUM_MM
    }
    result["root_direction"] = {}
    for key, cohort in (("lower_mpjpe", high[:, 0] <= -5), ("higher_mpjpe", low[:, 0] >= 5)):
        mask = common & cohort
        better = int((mask & (high[:, 1] < 0)).sum())
        worse = int((mask & (low[:, 1] > 0)).sum())
        result["root_direction"][key] = [better, int(mask.sum()) - better - worse, worse]
    groups = recipe_strata.summarize(indices, common, high[:, 0], low[:, 0])
    recipe_strata.verify(groups, len(common), result["common"], result["both"]["5"])
    return result | {"duration_height": groups}


def require_policy(stamp, failed, policy, earlier):
    manifest, row, last = policy
    proof = manifest.get("first_passes", {}).get(row["run"]) if earlier else last
    if (
        not proof
        or any(stamp[k] != row[k] for k in ("method", "recipe", "seed"))
        or any(stamp[k] != proof[k] for k in ("checkpoint_sha256", "policy_sha256"))
        or stamp["seconds"] != (proof["seconds"] if earlier else row["seconds"])
        or stamp["stage"] != (proof["stage"] if earlier else "final")
        or failed != (0 if earlier else row["failed"])
        or earlier != (stamp["save"] < stamp["saves"])
        or not 1 <= stamp["save"] <= stamp["saves"]
    ):
        raise ValueError("Replay does not match the certified first pass or the ranked final policy")


def checked_replay(path, policy, earlier, identity, lengths, methods):
    manifest, _, source = policy
    run = read(path.parents[2] / "run.json")
    if (run["commit"], run["adapter_sha256"]) != (source["upstream"], source["adapter_sha256"]):
        raise ValueError("Training implementation differs from the comparison report")
    stamp, env, failed, metrics = nominal_progress._load(path, identity, lengths, methods)
    if env != {k: manifest[k] for k in IDENTITY}:
        raise ValueError("Different library or evaluator")
    require_policy(stamp, int(failed.sum()), policy, earlier)
    return stamp, failed, metrics


def collect(store, method, reports, series):
    ranked = {}
    for path in reports:
        dashboard.load_group(path, ranked=ranked)
    policies, digest = recipe_consistency._policies(ranked, BONES.scope, method)
    manifest = policies[0][0]
    identity, bounds = nominal_progress.selection(store, "full", False)
    lengths = {i: end - start - 1 for i, start, end, _ in bounds}
    del bounds
    if len(series) != len(RULES["formal_seeds"]):
        raise ValueError("Expected three triples ordered by seed")
    flags, measurements, passes, methods = [], [], [], {}
    for i, paths in enumerate(series):
        official, budget = policies[2 * i : 2 * i + 2]
        a, b, c = paths
        if b.parents[2].resolve() != c.parents[2].resolve():
            raise ValueError("The first pass and last save need the same training ledger")
        failures, errors = [], []
        for index, (path, policy) in enumerate(zip((a, b, c), (official, budget, budget), strict=True)):
            stamp, failed, metrics = checked_replay(path, policy, index == 1, identity, lengths, methods)
            if index == 1:
                passes.append(stamp)
            failures.append(failed)
            errors.append(metrics)
        flags.append(failures)
        measurements.append(errors)
    return {
        "schema": "bones-earlier-references-v1",
        "diagnostic_only": True,
        "method": method,
        "policies_sha256": digest,
        "first_passes": passes,
        **summarize(np.asarray(flags), np.asarray(measurements), recipe_strata.groups(store, manifest)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--reports", nargs=2, type=Path, required=True, metavar=("OFFICIAL", "BUDGET30"))
    parser.add_argument(
        "--series",
        nargs=3,
        type=Path,
        action="append",
        required=True,
        metavar=("OFFICIAL_LAST", "BUDGET_FIRST_PASS", "BUDGET_LAST"),
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        parser.error("Choose a new output path")
    data = collect(args.store, args.method, args.reports, args.series)
    encoded = json.dumps(data, indent=2, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        f.write(encoded + "\n")
    print(json.dumps({"common": data["common"], "out": str(args.out)}))


if __name__ == "__main__":
    main()
