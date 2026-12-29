"""Pose and root errors on the exact Full-323K motions finished by all nine policies."""

import math
import sys

import numpy as np

from .catalog import FULL
from .method_pairs import ERRORS


def _valid(value):
    return type(value) in (float, int) and 0 <= value <= sys.float_info.max


def fill(values, meta, rows):
    """Keep only two dense columns per policy, aligned by private motion ID."""
    for i, outcomes in rows.items():
        for j, key in enumerate(ERRORS):
            value = outcomes["nominal"].get(key)
            if not _valid(value):
                raise ValueError("Expected nonnegative finite nominal measurements")
            values[i, j] = value
    for j, key in enumerate(ERRORS):
        reference = meta["profiles"]["nominal"].get(key)
        if not _valid(reference) or not math.isclose(values[:, j].mean(), reference, rel_tol=1e-10):
            raise ValueError("Different all-motion error in nominal replay")


def means(values):
    if not len(values):
        return None
    return dict(zip(ERRORS, values.mean(axis=0).T.tolist(), strict=True))


def collect(values, patterns, sources):
    """Columns 0 and 1 identify the source and duration. All other columns are failure intervals."""
    common = (patterns[:, 2:] == -1).all(axis=1)
    result = {"all": means(values)}
    for i, key in enumerate(sources):
        mask = patterns[:, 0] == i
        result[key] = {
            "common": means(values[mask & common]),
            "other": means(values[mask & ~common]),
            "all": means(values[mask]),
        }
    return result


def checked_array(obj, n):
    if not n:
        if obj is not None:
            raise ValueError("Empty motion set has no tracking error")
        return np.zeros((len(ERRORS), 9))
    if (
        not isinstance(obj, dict)
        or obj.keys() != set(ERRORS)
        or any(
            not isinstance(row, list) or len(row) != 9 or not all(map(_valid, row)) for row in obj.values()
        )
    ):
        raise ValueError("Expected one error per ordered policy and metric")
    return np.asarray([obj[k] for k in ERRORS], dtype=float)


def checked(data, tables):
    """Derive all denominators from the one-vote, full-duration joint counts."""
    if not isinstance(data, dict) or data.keys() != {"all", *tables}:
        raise ValueError("Missing source or aggregate errors")
    view = {}
    total = included = 0
    overall = np.zeros((len(ERRORS), 9))
    matched = np.zeros_like(overall)
    for key, group in tables.items():
        errors = data[key]
        if not isinstance(errors, dict) or errors.keys() != {"common", "other", "all"}:
            raise ValueError("Expected the shared completions and their complement")
        bins = group["full"][0]
        n, common = sum(bins), bins[0]
        kept = checked_array(errors["common"], common) * common
        other = checked_array(errors["other"], n - common) * (n - common)
        full = checked_array(errors["all"], n)
        if not np.allclose((kept + other) / n, full, rtol=1e-10, atol=1e-12):
            raise ValueError("Tracking errors disagree within a source")
        total += n
        included += common
        overall += full * n
        matched += kept
        view[key] = {"clips": n, "common_clips": common, "all": errors["all"], "common": errors["common"]}
    if not np.allclose(overall / total, checked_array(data["all"], total), rtol=1e-10, atol=1e-12):
        raise ValueError("Source errors contradict the pooled replay")
    view["library"] = {
        "clips": total,
        "common_clips": included,
        "all": data["all"],
        "common": dict(zip(ERRORS, (matched / included).tolist(), strict=True)) if included else None,
    }
    return view


def verify_ranked(view, rows, ranked):
    for i, row in enumerate(rows):
        key = FULL.scope, row["method"], row["recipe"], row["seed"]
        if key not in ranked:
            continue
        _, point = ranked[key]
        for name in ERRORS:
            value = point.get(name)
            if not _valid(value) or not math.isclose(value, view["library"]["all"][name][i], rel_tol=1e-10):
                raise ValueError("Shared nominal errors disagree with the ranked policy")
        if "library_pair" in point:
            for source, obs in point["library_pair"]["by_subset"]["nominal"].items():
                if not math.isclose(view[source]["all"]["mpjpe_mm"][i], obs["mpjpe_mm"], rel_tol=1e-10):
                    raise ValueError("Source error disagrees with paired training libraries")
