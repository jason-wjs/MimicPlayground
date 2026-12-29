"""Compare two methods on the same motions across the three formal training seeds."""

import sys
from itertools import combinations

import numpy as np

from .compare import RULES
from .sim import PROFILES

ERRORS = ("mpjpe_mm", "root_xy_cm")
SEEDS = RULES["formal_seeds"]
BINS = 2 ** len(SEEDS)


def failure_pattern(names, profile, failed):
    """Bit i is set for a failure at formal seed i in protocol order."""
    return sum(failed[name][profile].astype(np.uint8) << i for i, name in enumerate(names))


def paired_profile(groups, profile, failed, values):
    """Compare the shared motion rows of two complete groups in formal seed order."""
    left, right = (failure_pattern(names, profile, failed) for names in groups)
    bins = np.bincount(BINS * left + right, minlength=BINS**2).reshape(BINS, BINS)
    common = (left == 0) & (right == 0)
    result = {"failures": bins.tolist()}
    if not bins[0, 0]:
        return result | {"directions": [[0] * 3 for _ in range(3)], **dict.fromkeys(ERRORS)}
    a, b = (np.stack([values[name][profile][common] for name in names]) for names in groups)
    # Per metric, 0 / 1 / 2 means left strictly lower, tied or mixed, right strictly lower.
    pose, drift = np.select([(a < b).all(axis=0), (b < a).all(axis=0)], [0, 2], default=1).T
    result["directions"] = np.bincount(3 * pose + drift, minlength=9).reshape(3, 3).tolist()
    means = np.stack([a.mean(axis=1), b.mean(axis=1)])
    for i, metric in enumerate(ERRORS):
        result[metric] = means[:, :, i].tolist()
    return result


def collect(repeats, failed, values):
    """Use the dense arrays already verified for the condition report. No additional replay reads."""
    pairs = []
    for methods in combinations(sorted(repeats), 2):
        groups = [repeats[m]["runs"] for m in methods]
        profiles = {p: paired_profile(groups, p, failed, values) for p in PROFILES}
        pairs.append({"methods": list(methods), "profiles": profiles})
    return pairs


def _matrix(rows, size, n):
    return (
        isinstance(rows, list)
        and len(rows) == size
        and all(
            isinstance(r, list) and len(r) == size and all(type(x) is int and 0 <= x <= n for x in r)
            for r in rows
        )
    )


def _means(values, common):
    if not common:
        return values is None
    return (
        isinstance(values, list)
        and len(values) == 2
        and all(
            isinstance(row, list)
            and len(row) == len(SEEDS)
            and all(type(v) in (float, int) and 0 <= v <= sys.float_info.max for v in row)
            for row in values
        )
    )


def check(pairs, repeats, n, shared):
    expected = list(combinations(sorted(repeats), 2))
    if not expected or not isinstance(pairs, list) or len(pairs) != len(expected):
        raise ValueError("Expected one method pair for each two complete seed groups")
    for pair, methods in zip(pairs, expected, strict=True):
        if (
            not isinstance(pair, dict)
            or set(pair) != {"methods", "profiles"}
            or pair["methods"] != list(methods)
            or not isinstance(pair["profiles"], dict)
            or set(pair["profiles"]) != set(PROFILES)
        ):
            raise ValueError("Unexpected method pair or profile")
        for profile, row in pair["profiles"].items():
            a, b = (repeats[m]["profiles"][profile]["failure_patterns"] for m in methods)
            check_profile(row, a, b, n, shared)


def check_profile(row, a, b, n, shared=0):
    if not isinstance(row, dict) or set(row) != {"failures", "directions", *ERRORS}:
        raise ValueError("Unexpected method pair measurements")
    bins = row["failures"]
    if (
        not _matrix(bins, BINS, n)
        or list(map(sum, bins)) != a
        or list(map(sum, zip(*bins, strict=True))) != b
        or bins[0][0] < shared
    ):
        raise ValueError("Inconsistent method pair failure counts")
    common = bins[0][0]
    grid = row["directions"]
    if (
        not _matrix(grid, 3, common)
        or sum(map(sum, grid)) != common
        or not all(_means(row[k], common) for k in ERRORS)
    ):
        raise ValueError("Invalid method pair error comparison")
