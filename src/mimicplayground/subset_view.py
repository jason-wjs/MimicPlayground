"""Cross-check development overlap counts against the exact same saved policies."""

import math

from .compare import read
from .evaluate import SIZES
from .nominations import valid_digest
from .sim import PROFILES
from .subset_check import OPTIONAL

COUNTS = (
    "both_passed",
    "both_failed",
    "full_only",
    "subset_only",
    "outside_failed",
    "changed",
    "step_changes",
)
ERRORS = ("max_mpjpe_delta_mm", "max_root_delta_cm")


def _checked(values, subset_failed, full):
    n = SIZES["dev"]
    if not isinstance(values, dict) or values.keys() != set(COUNTS + ERRORS):
        raise ValueError("Missing or unexpected subset comparison fields")
    passed, failed, only_full, only_small, outside, changed, steps = (values[k] for k in COUNTS)
    if (
        any(type(values[k]) is not int or values[k] < 0 for k in COUNTS)
        or passed + failed + only_full + only_small != n
        or failed + only_small != subset_failed
        or failed + only_full + outside != full["failed"]
        or outside > full["count"] - n
        or not max(only_small + only_full, steps) <= changed <= n
        or any(
            type(values[k]) not in (float, int) or not math.isfinite(values[k]) or values[k] < 0
            for k in ERRORS
        )
        or (not changed and any(values[k] for k in ERRORS))
    ):
        raise ValueError("Inconsistent failure counts or changes on shared motions")
    return values


def attach(paths, datasets, sources):
    if not paths:
        return
    lookup = {}
    for scope, source in sources.items():
        for policy, view in zip(source["runs"], datasets[scope]["runs"], strict=True):
            lookup[source["protocol"], policy["recipe"], policy["method"], policy["seed"]] = (
                source,
                policy,
                view,
            )
    for path in paths:
        d = read(path)
        if (
            d["schema"] != "g1-subset-check-v1"
            or d["diagnostic_only"] is not True
            or d["subset"] != "dev"
            or d["reference"] not in ("final", "nominal")
            or not d["runs"]
        ):
            raise ValueError("Expected an independent development replay check")
        profiles = PROFILES if d["reference"] == "final" else ("nominal",)
        for record in d["runs"]:
            key = d["protocol"], record["recipe"], record["method"], record["seed"]
            if type(record["seed"]) is not int or key not in lookup:
                raise ValueError("Unknown or duplicate development policy")
            source, policy, view = lookup.pop(key)
            missing = record["missing_metadata"]
            if (
                any(d[k] != source[k] for k in ("fixture_sha256", "xml_sha256", "mujoco", "ort"))
                or any(
                    not valid_digest(record[k]) or record[k] != policy[k]
                    for k in ("policy_sha256", "checkpoint_sha256")
                )
                or record["seconds"] != policy["checkpoint_s"]
                or set(record["profiles"]) != set(profiles)
                or type(record["subset_count"]) is not int
                or record["subset_count"] != SIZES["dev"]
                or type(record["full_count"]) is not int
                or any(type(record[k]) is not int or record[k] < 1 for k in ("subset_batch", "full_batch"))
                or not isinstance(missing, list)
                or missing != [k for k in OPTIONAL if k in missing]
            ):
                raise ValueError("Different dev checkpoint, replay or runtime")
            for p in profiles:
                obs = view.get("sampling", {}).get(p)
                if not obs or record["full_count"] != obs["count"]:
                    raise ValueError("Subset comparison requires a matching full result")
                counts = _checked(record["profiles"][p], policy["profiles"][p]["failed"], obs)
                obs["agreement"] = counts | {
                    k: record[k] for k in ("subset_batch", "full_batch", "missing_metadata")
                }
