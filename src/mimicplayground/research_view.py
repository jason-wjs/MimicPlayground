"""Validate unranked, fixed-update research records for the offline G1 dashboard."""

import math
import re

from .catalog import BONES
from .compare import read
from .evaluate import SIZES
from .research import PROTOCOL, VARIANTS
from .sim import PROFILES
from .study_view import SIDES, profile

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
}
DIGESTS = ("states_sha256", "ids_sha256", "fixture_sha256", "xml_sha256", "monitor_sha256")
ARTIFACTS = ("configuration_sha256", "adapter_sha256", "checkpoint_sha256", "policy_sha256", "check_sha256")


def _hex(text, length):
    return isinstance(text, str) and len(text) == length and re.fullmatch("[0-9a-f]+", text)


def _point(item, stop):
    at, seconds = item["update"], item["checkpoint_s"]
    if (
        item["variant"] not in VARIANTS
        or type(at) is not int
        or not 0 < at <= stop
        or at % 50
        or any(not _hex(item[k], 64) for k in ARTIFACTS)
        or any(
            type(item[k]) not in (int, float) or not math.isfinite(item[k]) or item[k] < 0
            for k in ("checkpoint_s", "compile_s", "onnx_max_abs_error")
        )
        or not item["compile_s"] < seconds
    ):
        raise ValueError("Invalid research checkpoint")
    return {"variant": item["variant"], "update": at, "checkpoint_s": seconds}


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
                "profiles": {k: profile(pair["profiles"][k]) for k in PROFILES},
            }
        )
    first = next(iter(cohorts.values()))
    if len(first) < 2 or any(seeds != first for seeds in cohorts.values()):
        raise ValueError("Expected repeated comparisons on the same seeds")
    return result


def series(paths):
    result, seen = [], set()
    for path in paths:
        for row in rows(read(path)):
            key = (row["seed"], tuple((p["variant"], p["update"]) for p in row["points"]))
            if key in seen:
                raise ValueError("Duplicate published research pair")
            result.append(row)
            seen.add(key)
    return result
