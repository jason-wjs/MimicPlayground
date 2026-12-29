"""Validate unranked, fixed-update research records for the offline G1 dashboard."""

import math
import re

from .catalog import BONES
from .compare import read
from .evaluate import SIZES
from .research import PROTOCOL, VARIANTS
from .sim import PROFILES
from .study_view import SIDES, mark_repeats, profile

HEADER = {
    "schema": "g1-research-v1",
    "diagnostic_only": True,
    "method": "xmimic",
    "scope": BONES.scope,
    "protocol": BONES.protocol,
    "training_protocol": PROTOCOL,
    "split": "dev",
    "clips": SIZES["dev"],
    "init": "p_init",
}
CONTRASTS = {
    "joint_reward": ("control", "joint"),
    "hard_moments": ("control", "hard-moments"),
    "delay_randomization": ("delay-control", "delay"),
    "delay_joint_reward": ("delay", "delay-joint"),
}
DIGESTS = ("states_sha256", "ids_sha256", "fixture_sha256", "xml_sha256", "monitor_sha256")
ARTIFACTS = ("configuration_sha256", "adapter_sha256", "checkpoint_sha256", "policy_sha256", "check_sha256")


def _hex(text, length):
    return isinstance(text, str) and len(text) == length and re.fullmatch("[0-9a-f]+", text)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _point(item, stop):
    at, seconds = item["update"], item["checkpoint_s"]
    if (
        item["variant"] not in VARIANTS
        or type(at) is not int
        or not 0 < at <= stop
        or at % 50
        or any(not _hex(item[k], 64) for k in ARTIFACTS)
        or ("cache_sha256" in item and not _hex(item["cache_sha256"], 64))
        or any(
            not _number(item[k]) or item[k] < 0 for k in ("checkpoint_s", "compile_s", "onnx_max_abs_error")
        )
        or not item["compile_s"] < seconds
    ):
        raise ValueError("Invalid research checkpoint")
    return {"variant": item["variant"], "update": at, "checkpoint_s": seconds}


def _profiles(items):
    """Verify optional motion-level aggregates before reducing them for the dashboard."""
    result = {name: profile(items[name]) for name in PROFILES}
    nominal = result["nominal"]
    for name, view in result.items():
        n = view["common_success"]
        changes = items[name].get("mpjpe_change_mm")
        if changes is not None and bool(changes) != bool(n):
            raise ValueError("Inconsistent paired motion coverage")
        if changes and (
            not _number(changes["median"])
            or any(type(changes[k]) is not int or changes[k] < 0 for k in ("improved", "worsened"))
            or changes["improved"] + changes["worsened"] > n
        ):
            raise ValueError("Inconsistent paired motion counts")
        if changes:
            view["mpjpe_change_mm"] = {k: changes[k] for k in ("median", "improved", "worsened")}
        penalty = items[name].get("excess_mpjpe_mm")
        if penalty is None:
            continue
        shared = penalty["common_success"]
        m = nominal["common_success"]
        if (
            name == "nominal"
            or type(shared) is not int
            or not max(n + m - SIZES["dev"], 0) <= shared <= min(n, m)
        ):
            raise ValueError("Invalid perturbation coverage")
        if not shared:
            if set(penalty) != {"common_success"}:
                raise ValueError("No shared motions for this perturbation")
            continue
        if any(not _number(penalty[k]) for k in (*SIDES, "delta")) or not math.isclose(
            penalty["candidate"] - penalty["baseline"], penalty["delta"], abs_tol=1e-9
        ):
            raise ValueError("Inconsistent perturbation delta")
        if n == shared == m:
            for i, side in enumerate(SIDES):
                difference = view["rows"][i]["mpjpe_mm"] - nominal["rows"][i]["mpjpe_mm"]
                if not math.isclose(difference, penalty[side], abs_tol=1e-9):
                    raise ValueError("Inconsistent perturbation cost")
        view["excess_mpjpe_mm"] = {k: penalty[k] for k in ("common_success", *SIDES, "delta")}
    return result


def rows(data):
    """Each contrast includes the same seed set at each compared checkpoint."""
    kind, stop = data["contrast"], data["iterations"]
    if (
        any(data.get(k) != v for k, v in HEADER.items())
        or data["diagnostic_only"] is not True
        or data["revision"] not in (BONES.revision, "local-v003")
        or any(not _hex(data[k], 64) for k in DIGESTS)
        or not _hex(data["commit"], 40)
        or any(not re.fullmatch(r"\d+(?:\.\d+)+", data[k]) for k in ("mujoco", "ort"))
        or type(stop) is not int
        or stop <= 0
        or stop % 50
        or not data["pairs"]
    ):
        raise ValueError("Expected an unranked BONES G1 development study")
    result, configs, cohorts, archives = [], {}, {}, {}
    caches = {}
    recorded = "cache_sha256" in data["pairs"][0]["baseline"]
    for pair in data["pairs"]:
        seed = pair["seed"]
        if type(seed) is not int or seed < 0 or set(pair["profiles"]) != set(PROFILES):
            raise ValueError("Invalid seed or missing research condition")
        a, b = points = [_point(pair[s], stop) for s in SIDES]
        variants = (a["variant"], b["variant"])
        if kind == "training_duration":
            if (
                variants[0] != variants[1]
                or a["update"] >= b["update"]
                or a["checkpoint_s"] >= b["checkpoint_s"]
            ):
                raise ValueError("Expected two ordered checkpoints from one run")
        elif CONTRASTS.get(kind) != variants or a["update"] != b["update"]:
            raise ValueError("Mismatched updates or intervention")
        for side in SIDES:
            item = pair[side]
            name, digest = item["variant"], item["configuration_sha256"]
            if recorded != ("cache_sha256" in item) or caches.setdefault(
                (name, seed), item.get("cache_sha256")
            ) != item.get("cache_sha256"):
                raise ValueError("Inconsistent initial compiler cache evidence")
            key = (name, seed, item["update"])
            if configs.setdefault(name, digest) != digest or archives.setdefault(key, item) != item:
                raise ValueError("Inconsistent configurations or checkpoints")
        seeds = cohorts.setdefault((variants, a["update"], b["update"]), set())
        if seed in seeds:
            raise ValueError("Duplicate research pair")
        seeds.add(seed)
        result.append(
            {
                "title": BONES.title,
                "method": "xmimic",
                "kind": "fixed_updates",
                "contrast": kind,
                "seed": seed,
                "points": points,
                "profiles": _profiles(pair["profiles"]),
            }
        )
        if recorded:
            result[-1]["same_cache_start"] = caches[a["variant"], seed] == caches[b["variant"], seed]
    first = next(iter(cohorts.values()))
    if len(first) < 2 or any(seeds != first for seeds in cohorts.values()):
        raise ValueError("Expected repeated comparisons on the same seeds")
    if "device_matching" in data:
        match = data["device_matching"]
        if (
            not isinstance(match, dict)
            or set(match) != {"within_seed", "gpu_model", "memory_mib", "devices"}
            or match["within_seed"] is not True
            or match["gpu_model"] not in ("NVIDIA H100 80GB HBM3", "NVIDIA H100 PCIe")
            or type(match["memory_mib"]) is not int
            or not 78000 <= match["memory_mib"] <= 84000
            or type(match["devices"]) is not int
            or not 1 <= match["devices"] <= len(first)
        ):
            raise ValueError("Expected matched research devices within each seed")
        for row in result:
            row.update(devices=match["devices"], iterations=stop)
    return result


def series(paths, repeats=()):
    result, seen, sources = [], set(), []
    for i, path in enumerate(paths):
        data = read(path)
        report = rows(data)
        sources.append((data, report))
        mark_repeats(report, f"research-{i}")
        for row in report:
            key = (row["seed"], tuple((p["variant"], p["update"]) for p in row["points"]))
            if key in seen:
                raise ValueError("Duplicate published research pair")
            result.append(row)
            seen.add(key)
    if repeats:
        from .research_repeat_view import attach

        attach(repeats, sources)
    return result
