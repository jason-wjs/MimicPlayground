"""Compare the BONES motions shared by two trained policies, preserving separate rankings."""

import json
import math

from . import data, final_pairs, full
from .catalog import BONES, FULL
from .compare import read
from .sim import PROFILES

SCHEMA = "g1-training-library-pair-v1"


def _resolve(ranked, method, recipe, seed):
    datasets = (BONES, FULL)
    keys = [(d.scope, method, recipe, seed) for d in datasets]
    pair, digest, setups = final_pairs.resolve(ranked, keys)
    # These two pinned fixtures have the same 29 corrected joint positions for
    # every BONES clip. The DR seed depends only on the unchanged global clip ID.
    for spec, config in zip(datasets, setups, strict=True):
        larger = spec is FULL
        expected = {
            "protocol": spec.protocol,
            "revision": spec.revision if larger else "local-v003",
            "clips": spec.clips,
            "frames": spec.frames,
            "init": "p_init",
            "index_sha256": full.INDEX_SHA if larger else data.INDEX_SHA,
            "ordered_names_sha256": full.NAMES_SHA if larger else data.NAMES_SHA,
            "states": full.STATES_SHA if larger else full.PREFIX_STATES_SHA,
            "fixture_sha256": full.FIXTURE_SHA if larger else full.PREFIX_FIXTURE_SHA,
        }
        if any(config[k] != v for k, v in expected.items()):
            raise ValueError("Expected the pinned evaluation library and initial state")
    a, b = setups
    shared = (
        "xml_sha256",
        "mujoco",
        "ort",
        "rules_sha256",
        "budget_s",
        "gpu",
        "driver",
        "memory_mib",
        "upstream",
    )
    if recipe not in ("official", "budget30") or any(a[k] != b[k] for k in shared):
        raise ValueError("Expected the same recipe, upstream, hardware and simulator")
    return pair, digest, any(a[k] != b[k] for k in final_pairs.IMPLEMENTATION)


def _blocks():
    counts = {"bones_seed": BONES.clips, **{name: v[0] for name, v in full.SUBSETS.items()}}
    start, blocks = 0, {}
    for name, n in counts.items():
        blocks[name] = slice(start, start + n)
        start += n
    if start != FULL.clips:
        raise ValueError("Source blocks must cover the complete library")
    return blocks


def collect(ranked, method, recipe, seed, paths):
    """Check all outcomes before restricting the paired changes to the common library."""
    pair, digest, _ = _resolve(ranked, method, recipe, seed)
    trials = final_pairs.measure(paths, pair)
    values, failed = trials[1]
    result = {
        "schema": SCHEMA,
        "diagnostic_only": True,
        "method": method,
        "recipe": recipe,
        "seed": seed,
        "pair_sha256": digest,
        "profiles": final_pairs.changes(trials),
        "by_subset": {
            p: {
                name: {
                    "clips": block.stop - block.start,
                    "failed": int(failed[p][block].sum()),
                    "mpjpe_mm": float(values[p][block, 0].mean()),
                }
                for name, block in _blocks().items()
            }
            for p in PROFILES
        },
    }
    checked(result, ranked)
    return result


def _prefix(by_subset, last):
    """Check disjoint blocks against every ranked failure count and clip-weighted mean."""
    blocks = _blocks()
    prefix = {}
    for p, sources in by_subset.items():
        if not isinstance(sources, dict) or sources.keys() != blocks.keys():
            raise ValueError("Expected all three sources")
        failed, error = 0, 0.0
        for name, block in blocks.items():
            s = sources[name]
            if not isinstance(s, dict) or set(s) != {"clips", "failed", "mpjpe_mm"}:
                raise ValueError("Unexpected source metrics")
            n, losses, mean = s["clips"], s["failed"], s["mpjpe_mm"]
            if (
                type(n) is not int
                or n != block.stop - block.start
                or type(losses) is not int
                or not 0 <= losses <= n
                or type(mean) not in (int, float)
                or not math.isfinite(mean)
                or mean < 0
            ):
                raise ValueError("Invalid source count or error")
            failed += losses
            error += n * mean
        k = "" if p == "nominal" else p + "_"
        if last[k + "failed"] != failed or not math.isclose(
            error / FULL.clips, last[k + "mpjpe_mm"], rel_tol=1e-10
        ):
            raise ValueError("Source measurements disagree with the Full-323K policy")
        prefix[k + "failed"] = sources["bones_seed"]["failed"]
    return prefix


def checked(result, ranked):
    fields = {"schema", "diagnostic_only", "method", "recipe", "seed", "pair_sha256", "profiles", "by_subset"}
    if (
        not isinstance(result, dict)
        or set(result) != fields
        or result["schema"] != SCHEMA
        or result["diagnostic_only"] is not True
        or not isinstance(result["by_subset"], dict)
        or set(result["by_subset"]) != set(PROFILES)
    ):
        raise ValueError("Invalid training library comparison")
    pair, digest, changed = _resolve(ranked, result["method"], result["recipe"], result["seed"])
    if result["pair_sha256"] != digest:
        raise ValueError("Library evidence does not match the released policies")
    left, right = [row for _, row, _ in pair]
    final_pairs.validate(result["profiles"], left, _prefix(result["by_subset"], right))
    return left, right, changed


def attach(paths, ranked):
    for path in paths:
        result = read(path)
        left, right, changed = checked(result, ranked)
        if "library_pair" in left or "library_pair" in right:
            raise ValueError("Duplicate training library comparison")
        view = {
            "clips": BONES.clips,
            "seconds": [left["seconds"], right["seconds"]],
            "different_code": changed,
            "profiles": result["profiles"],
            "by_subset": result["by_subset"],
        }
        left["library_pair"] = right["library_pair"] = view


def publish(args):
    from .dashboard import load_group

    ranked = {}
    a, b = [load_group(report, ranked=ranked) for report in (args.bones, args.full)]
    if (a["scope"], b["scope"]) != (BONES.scope, FULL.scope) or a["recipe"] != b["recipe"]:
        raise ValueError("Supply BONES and Full-323K comparison reports for one recipe")
    result = collect(ranked, args.method, a["recipe"], args.seed, args.replays)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    return result
