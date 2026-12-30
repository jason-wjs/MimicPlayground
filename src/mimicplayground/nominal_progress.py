"""Compare two or three complete nominal checkpoints on exactly the same successful motions."""

import json
from itertools import pairwise

import numpy as np

from .boards import checkpoint_ledger, replay_evidence
from .catalog import FULL
from .compare import IDENTITY, RULES, read
from .data import sha
from .diagnostics import benchmark_inputs
from .evaluate import selection
from .failure_timing import SOURCES
from .nominations import _failure, valid_digest
from .recipe_consistency import MINIMUM_MM


def _means(values):
    pose, root = values.T.tolist()
    out = {"mpjpe_mm": pose, "root_xy_cm": root}
    if len(pose) == 3:
        first, middle, last = pose
        out["first_fraction"] = (
            (first - middle) / (first - last) if first is not None and first > last else None
        )
    return out


def population(failed, measurements):
    """Rows are seeds, columns are saves. Form the intersection over both axes before averaging."""
    seeds, stages, n = failed.shape
    keep = ~failed.any(axis=(0, 1))
    common = int(keep.sum())
    errors = measurements[:, :, keep, :]
    if common:
        means = errors.mean(axis=2)
    else:
        means = np.full((seeds, stages, 2), None)
    changes = np.diff(errors[:, :, :, 0], axis=1)
    directions = np.sign(changes).astype(int) + 1
    rows = []
    for i, flags in enumerate(failed):
        counts = directions[i, 0]
        if stages == 3:
            counts = counts * 3 + directions[i, 1]
        shape = (3,) * (stages - 1)
        rows.append(
            {
                "failed": flags.sum(axis=1).tolist(),
                "lost": (~flags[:-1] & flags[1:]).sum(axis=1).tolist(),
                "recovered": (flags[:-1] & ~flags[1:]).sum(axis=1).tolist(),
                "directions": np.bincount(counts, minlength=3 ** (stages - 1)).reshape(shape).tolist(),
                **_means(means[i]),
            }
        )
    return {
        "clips": n,
        "common": common,
        "initial_failure_counts": np.bincount(failed[:, 0].sum(axis=0), minlength=seeds + 1).tolist(),
        "always_better": int((changes < 0).all(axis=(0, 1)).sum()),
        "always_worse": int((changes > 0).all(axis=(0, 1)).sum()),
        "minimum_mm": {
            str(k): [
                int((changes <= -k).all(axis=(0, 1)).sum()),
                int((changes >= k).all(axis=(0, 1)).sum()),
            ]
            for k in MINIMUM_MM
        },
        "better_seed_counts": np.bincount(
            (changes < 0).all(axis=1).sum(axis=0), minlength=seeds + 1
        ).tolist(),
        **_means(means.mean(axis=0) if common else means[0]),
        "runs": rows,
    }


def _load(path, identity, lengths, methods):
    if path.name not in ("nominal", "final") or path.parent.parent.name != "eval":
        raise ValueError("Expected a full nominal or final replay under its checkpoint")
    folder, run = path.parent, path.parents[2]
    info = read(run / "run.json")
    benchmark_inputs(run, info, identity, methods)
    saves = checkpoint_ledger(run, info["budget_s"])
    pos = next((i for i, ck in enumerate(saves) if ck["file"] == folder.name), None)
    if pos is None or sha(run / "weights" / folder.name) != saves[pos]["sha256"]:
        raise ValueError("Unknown or changed checkpoint")
    ck = saves[pos]
    summary, rows = replay_evidence(folder, path.name, ck, info)
    if (
        any(summary.get(k) != v for k, v in identity.items())
        or not valid_digest(summary["xml_sha256"])
        or not valid_digest(summary["policy_sha256"])
        or ("check_sha256" in summary and summary["check_sha256"] != sha(folder / "policy.check.npz"))
        or len(rows) != len(lengths)
    ):
        raise ValueError("Different library, simulator or parity fixture")
    stamp = {
        "method": info["method"],
        "recipe": info["recipe"],
        "seed": info["seed"],
        "save": pos + 1,
        "saves": len(saves),
        "seconds": ck["seconds"],
        "stage": path.name,
        "checkpoint_sha256": ck["sha256"],
        "policy_sha256": summary["policy_sha256"],
    }
    failed = np.empty(len(lengths), dtype=bool)
    measured = np.empty((len(lengths), 2))
    for i, d in rows.items():
        m = d["nominal"]
        failed[i] = _failure(m, lengths[i])
        measured[i] = m["mpjpe_mm"], m["root_xy_cm"]
    if not np.isfinite(measured).all() or (measured < 0).any():
        raise ValueError("Invalid nominal errors")
    return stamp, {k: summary[k] for k in IDENTITY}, failed, measured


def _series(paths, stamps):
    recipes = [r["recipe"] for r in stamps]
    roots = {p.parents[2].resolve() for p in paths}
    if (
        len({(r["method"], r["seed"]) for r in stamps}) != 1
        or stamps[0]["seed"] not in RULES["formal_seeds"]
        or any(r["stage"] not in ("nominal", "final") for r in stamps)
    ):
        raise ValueError("Use complete replays of the same method and formal seed")
    if len(roots) == 1:
        if len(set(recipes)) != 1 or any(
            a["save"] >= b["save"] or a["seconds"] >= b["seconds"] for a, b in pairwise(stamps)
        ):
            raise ValueError("Checkpoints must follow the same training ledger")
    elif recipes != ["official", "budget30"] or any(r["save"] != r["saves"] for r in stamps):
        raise ValueError("Across runs, use the two final saves from Official and Budget30 in that order")
    return stamps[0]["method"], recipes


def collect(series, store):
    if not series or len(series[0]) not in (2, 3) or any(len(row) != len(series[0]) for row in series):
        raise ValueError("Give two or three complete replays for each seed")
    identity, bounds = selection(store, "full", False)
    lengths = {i: end - start - 1 for i, start, end, _ in bounds}
    del bounds
    setup = runtime = None
    groups, methods = {}, {}
    for paths in series:
        stamps, outcomes, metrics = [], [], []
        for path in paths:
            stamp, actual, failed, measured = _load(path, identity, lengths, methods)
            if runtime is not None and runtime != actual:
                raise ValueError("Different replay environments")
            runtime = actual
            stamps.append(stamp)
            outcomes.append(failed)
            metrics.append(measured)
        key = _series(paths, stamps)
        seed = stamps[0]["seed"]
        if (setup is not None and setup != key) or seed in groups:
            raise ValueError("Different methods, recipe sequences or duplicate training seed")
        setup = key
        groups[seed] = (stamps, outcomes, metrics)
    rows, failures, samples = zip(*(groups[s] for s in sorted(groups)), strict=True)
    flags, values = np.array(failures), np.array(samples)
    result = {
        "schema": "g1-nominal-progress-v1",
        "diagnostic_only": True,
        "scope": identity["scope"],
        "protocol": identity["protocol"],
        **{k: runtime[k] for k in ("fixture_sha256", "xml_sha256", "ort", "mujoco")},
        "series": list(rows),
        "all": population(flags, values),
    }
    if identity["scope"] == FULL.scope:
        start = 0
        result["sources"] = {}
        for key, (clips, _) in SOURCES.items():
            stop = start + clips
            result["sources"][key] = population(flags[:, :, start:stop], values[:, :, start:stop])
            start = stop
        if start != len(lengths):
            raise ValueError("Unexpected Full-323K block sizes")
    return result


def publish(args):
    if args.out.exists() or args.out.is_symlink():
        raise ValueError("Choose a new nominal progress output path")
    data = collect(args.series, args.store)
    encoded = json.dumps(data, indent=2, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        f.write(encoded + "\n")
    return {"seeds": len(data["series"]), "common": data["all"]["common"], "out": str(args.out)}
