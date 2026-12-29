"""Bind a second H100 run to the original development results without counting a new seed."""

import math
from collections import defaultdict

from .compare import read
from .research_view import ARTIFACTS, DIGESTS, HEADER, _hex, _point
from .sim import PROFILES
from .study_view import SIDES, _integer, _value

CONTEXT = (*DIGESTS, "revision", "commit", "mujoco", "ort")
DEVICE = ("gpu_model", "memory_mib")
POINT = {*ARTIFACTS, "cache_sha256", "variant", "update", "checkpoint_s", "compile_s", "onnx_max_abs_error"}


def _exceeds(a, b):
    return a > b and not math.isclose(a, b, rel_tol=1e-12)


def _motion_changes(stats, failures):
    keys = ("shared", "lost", "recovered", "changed_rows")
    if set(stats) != {*keys, "mean_abs_delta_mm", "max_abs_delta_mm"}:
        raise ValueError("Unexpected repeat motion fields")
    shared, lost, recovered, changed = (_integer(stats[k]) for k in keys)
    if (
        shared + lost != HEADER["clips"] - failures
        or recovered > failures
        or not lost + recovered <= changed <= HEADER["clips"]
    ):
        raise ValueError("Repeat outcomes disagree with the original replay")
    mean, peak = stats["mean_abs_delta_mm"], stats["max_abs_delta_mm"]
    if shared:
        # Only changed rows that succeeded on both devices can contribute to the sum.
        total = _value(mean) * shared
        limit = _value(peak) * min(shared, changed - lost - recovered)
        if _exceeds(peak, total) or _exceeds(total, limit) or not math.isfinite(total):
            raise ValueError("Repeat errors disagree with changed motion counts")
    elif mean is not None or peak is not None:
        raise ValueError("No shared motions for repeat errors")
    return stats


def _actor(case, original, other):
    same_archive = original["checkpoint_sha256"] == other["checkpoint_sha256"]
    same_policy = original["policy_sha256"] == other["policy_sha256"]
    actor = case["actor"]
    if set(actor) != {
        "tensor_count",
        "changed_tensors",
        "fixture_rows",
        "native_max_abs_delta",
        "onnx_max_abs_delta",
        "native_onnx_relative_peak",
    }:
        raise ValueError("Unexpected repeated actor fields")
    count = _integer(actor["tensor_count"], 1)
    changed = _integer(actor["changed_tensors"])
    native, onnx = (_value(actor[k + "_max_abs_delta"]) for k in ("native", "onnx"))
    peaks = actor["native_onnx_relative_peak"]
    if (
        case["same_weights"] is not same_archive
        or case["same_policy"] is not same_policy
        or changed > count
        or _integer(actor["fixture_rows"]) != 4
        or not isinstance(peaks, list)
        or len(peaks) != 2
        or (same_archive and (changed or native))
        or (same_policy and onnx)
    ):
        raise ValueError("Inconsistent repeat actor evidence")
    return {
        "same_archive": same_archive,
        "same_policy": same_policy,
        "tensor_count": count,
        "changed_tensors": changed,
        "native_max_abs_delta": native,
        "export_max_abs_delta": onnx,
        "relative_peak": max(map(_value, peaks)),
    }


def _attach(data, matches):
    expected = HEADER | {"schema": "g1-research-repeat-v1"}
    if (
        set(data)
        != {*expected, *CONTEXT, *DEVICE, "seed", "variant", "cache_sha256", "runtime_sha256", "checkpoints"}
        or any(data.get(k) != v for k, v in expected.items())
        or data["diagnostic_only"] is not True
        or not _hex(data["runtime_sha256"], 64)
        or not _hex(data["cache_sha256"], 64)
        or not data["checkpoints"]
    ):
        raise ValueError("Expected a cross-device development repeat")
    seed = _integer(data["seed"])
    previous = 0
    stop = data["checkpoints"][-1]["update"]
    for case in data["checkpoints"]:
        if set(case) != {"points", "update", "same_weights", "same_policy", "actor", "profiles"}:
            raise ValueError("Unexpected repeat checkpoint fields")
        original, other = case["points"]
        update = _integer(case["update"], previous + 1)
        for point in (original, other):
            if set(point) != POINT:
                raise ValueError("Unexpected repeat policy fields")
            _point(point, stop)
            if (
                point["variant"] != data["variant"]
                or point["update"] != update
                or point.get("cache_sha256") != data["cache_sha256"]
                or any(point[k] != original[k] for k in ("adapter_sha256", "configuration_sha256"))
            ):
                raise ValueError("Repeat training inputs disagree")
        previous = update
        actor = _actor(case, original, other)
        targets = matches.get((seed, original["checkpoint_sha256"]))
        if not targets or set(case["profiles"]) != set(PROFILES):
            raise ValueError("Unmatched repeat checkpoint or conditions")
        for source, item, row, i in targets:
            arm = row["points"][i]
            if (
                item != original
                or "reproduction" in arm
                or any(data[k] != source[k] for k in CONTEXT)
                or any(data[k] != source.get("device_matching", {}).get(k) for k in DEVICE)
                or stop != source["iterations"]
            ):
                raise ValueError("Repeat does not identify one matching original study checkpoint")
            profiles = {
                p: _motion_changes(case["profiles"][p], row["profiles"][p]["rows"][i]["failed"])
                for p in PROFILES
            }
            arm["reproduction"] = {**actor, "profiles": profiles}


def attach(paths, sources):
    """Reuse matching evidence when two research contrasts share the same original arm."""
    matches = defaultdict(list)
    for data, report in sources:
        for pair, row in zip(data["pairs"], report, strict=True):
            for i, side in enumerate(SIDES):
                item = pair[side]
                matches[row["seed"], item["checkpoint_sha256"]].append((data, item, row, i))
    for path in paths:
        _attach(read(path), matches)
