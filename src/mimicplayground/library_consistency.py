"""Compare three matched seeds trained on BONES and on Full, using the shared BONES block."""

import json
import math

import numpy as np

from . import final_pairs, library_pairs, method_pairs
from .catalog import BONES, FULL
from .compare import read
from .method_pairs import BINS, ERRORS, SEEDS
from .sim import PROFILES

SCHEMA = "g1-training-library-consistency-v1"
SCOPES = (BONES.scope, FULL.scope)


def _resolve(ranked, method, recipe):
    for seed in SEEDS:
        library_pairs._resolve(ranked, method, recipe, seed)
    keys = [(scope, method, recipe, s) for s in SEEDS for scope in SCOPES]
    policies, digest, configs = final_pairs.resolve(ranked, keys)
    if any(config != configs[i % 2] for i, config in enumerate(configs)):
        raise ValueError("Training or replay setup changed across seeds within a library")
    return policies, digest


def collect(ranked, groups, method, recipe, paths):
    """Read each complete replay once before restricting errors to the six-policy intersection."""
    policies, digest = _resolve(ranked, method, recipe)
    trials = final_pairs.measure(paths, policies)
    n = policies[0][1]["count"]
    values = {i: {p: x[:n] for p, x in v.items()} for i, (v, _) in enumerate(trials)}
    failed = {i: {p: x[:n] for p, x in f.items()} for i, (_, f) in enumerate(trials)}
    left, right = range(0, len(policies), 2), range(1, len(policies), 2)
    profiles = {}
    blocks = library_pairs._blocks()
    for p in PROFILES:
        masks = method_pairs.failure_pattern(right, p, {i: trials[i][1] for i in right})
        profiles[p] = {
            "overlap": method_pairs.paired_profile((left, right), p, failed, values),
            "sources": {k: np.bincount(masks[block], minlength=BINS).tolist() for k, block in blocks.items()},
        }
    pairs = [
        {
            "profiles": final_pairs.changes(trials[i : i + 2]),
            "by_subset": {
                p: {k: {"failed": int(trials[i + 1][1][p][block].sum())} for k, block in blocks.items()}
                for p in PROFILES
            },
        }
        for i in left
    ]
    _checked_profiles(profiles, pairs, groups, method, recipe)
    return {
        "schema": SCHEMA,
        "diagnostic_only": True,
        "method": method,
        "recipe": recipe,
        "policies_sha256": digest,
        "profiles": profiles,
    }


def _check_seed(overlap, pair, i):
    """Every full-population result must agree with its single-seed pairing."""
    bins = overlap["failures"]
    common = bins[0][0]
    bit = 1 << i
    lost = sum(n for l, row in enumerate(bins) for r, n in enumerate(row) if not l & bit and r & bit)
    recovered = sum(n for l, row in enumerate(bins) for r, n in enumerate(row) if l & bit and not r & bit)
    grid = overlap["directions"]
    if (
        lost != pair["lost"]
        or recovered != pair["recovered"]
        or common > pair["common"]
        or sum(grid[0]) > pair["worse"]
        or sum(grid[2]) > pair["better"]
    ):
        raise ValueError("Changes disagree with a matched seed")
    if common:
        # The nonnegative errors on the intersection are a subset of the pair totals.
        for metric in ERRORS:
            for j in (0, 1):
                total = pair[metric][j] * pair["common"]
                shared = overlap[metric][j][i] * common
                if (shared > total or common == pair["common"]) and not math.isclose(
                    total, shared, rel_tol=1e-10
                ):
                    raise ValueError("Impossible errors on the common BONES motions")


def _checked_profiles(profiles, pairs, groups, method, recipe):
    repeats = {
        g["scope"]: g.get("conditions", {}).get("repeatability", {}).get(method)
        for g in groups
        if g["recipe"] == recipe and g["cohort"] == "comparison"
    }
    if not all(repeats.get(s) for s in SCOPES):
        raise ValueError("Expected all three seeds and condition reports on each library")
    if not isinstance(profiles, dict) or set(profiles) != set(PROFILES):
        raise ValueError("Missing library condition")
    blocks = library_pairs._blocks()
    for p, data in profiles.items():
        if not isinstance(data, dict) or data.keys() != {"overlap", "sources"}:
            raise ValueError("Invalid training library comparison")
        sources, overlap = data["sources"], data["overlap"]
        if not isinstance(sources, dict) or sources.keys() != blocks.keys():
            raise ValueError("Expected a failure histogram for each Full source")
        for name, block in blocks.items():
            bins = sources[name]
            if (
                not isinstance(bins, list)
                or len(bins) != BINS
                or any(type(x) is not int or x < 0 for x in bins)
                or sum(bins) != block.stop - block.start
            ):
                raise ValueError("Invalid source failure histogram")
            for i, pair in enumerate(pairs):
                if sum(x for k, x in enumerate(bins) if k & (1 << i)) != pair["by_subset"][p][name]["failed"]:
                    raise ValueError("Source failures disagree with a single-seed library pair")
        a, b = (repeats[s]["profiles"][p]["failure_patterns"] for s in SCOPES)
        if [sum(c) for c in zip(*sources.values(), strict=True)] != b:
            raise ValueError("Source histograms disagree with Full repeatability")
        method_pairs.check_profile(overlap, a, sources["bones_seed"], sum(a))
        for i, pair in enumerate(pairs):
            _check_seed(overlap, pair["profiles"][p], i)


def _summary(data):
    overlap = data["overlap"]
    bins = overlap["failures"]
    return {
        "common": bins[0][0],
        "lost_any": sum(n for i, row in enumerate(bins) for j, n in enumerate(row) if j & ~i),
        "recovered_any": sum(n for i, row in enumerate(bins) for j, n in enumerate(row) if i & ~j),
        "directions": overlap["directions"],
        **{k: overlap[k] for k in ERRORS},
        "sources": {k: {"any": sum(v[1:]), "all": v[-1]} for k, v in data["sources"].items()},
    }


def attach(paths, ranked, groups):
    for path in paths:
        data = read(path)
        if (
            not isinstance(data, dict)
            or data.keys() != {"schema", "diagnostic_only", "method", "recipe", "policies_sha256", "profiles"}
            or data["schema"] != SCHEMA
            or data["diagnostic_only"] is not True
        ):
            raise ValueError("Expected a six-policy training library comparison")
        method, recipe = data["method"], data["recipe"]
        policies, digest = _resolve(ranked, method, recipe)
        if data["policies_sha256"] != digest or any("library_pair" not in row for _, row, _ in policies):
            raise ValueError("Missing or mismatched training library pairs")
        pairs = [row["library_pair"] for _, row, _ in policies[::2]]
        if any("cohort" in pair for pair in pairs):
            raise ValueError("Duplicate library cohort")
        _checked_profiles(data["profiles"], pairs, groups, method, recipe)
        view = {p: _summary(d) for p, d in data["profiles"].items()}
        for pair in pairs:
            pair["cohort"] = view


def publish(args):
    from .dashboard import load_group

    ranked = {}
    groups = [load_group(report, ranked=ranked) for report in (args.bones, args.full)]
    if tuple(g["scope"] for g in groups) != SCOPES or groups[0]["recipe"] != groups[1]["recipe"]:
        raise ValueError("Supply BONES and Full-323K comparison reports for one recipe")
    result = collect(ranked, groups, args.method, groups[0]["recipe"], args.replays)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as dest:
        dest.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
