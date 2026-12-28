"""Bind the timing study to the same verified policies shown in development results."""

import math

from .compare import RULES, read
from .evaluate import SIZES

PERCENTILES = ("p50_ms", "p95_ms", "p99_ms", "p99_9_ms", "max_ms")
IDENTITY = ("protocol", "fixture_sha256", "xml_sha256", "mujoco", "ort")
KEY = ("method", "recipe", "seed")


def _trial(record, limit):
    data = {k: record[k] for k in (*PERCENTILES, "samples", "other_pct", "off_cpu_pct", "at_or_above_limit")}
    count, misses = data["samples"], data["at_or_above_limit"]
    values = [data[k] for k in PERCENTILES]
    if (
        any(type(x) not in (float, int) or not math.isfinite(x) for x in data.values())
        or type(count) is not int
        or count < SIZES["quick"]
        or type(misses) is not int
        or not 0 <= misses <= count
        or bool(misses) != (data["max_ms"] >= limit)
        or not 0 <= data["other_pct"] <= 10
        or not 0 <= data["off_cpu_pct"] <= 10
        or min(values) <= 0
        or sorted(values) != values
    ):
        raise ValueError("Invalid timing distribution or guard measurements")
    return data


def index(paths):
    lookup = {}
    for path in paths:
        d = read(path)
        limit = RULES["latency_limit_ms"]
        if (
            d["schema"] != "g1-latency-pair-v1"
            or d["diagnostic_only"] is not True
            or d["limit_ms"] != limit
            or d["clips"] != SIZES["quick"]
            or not d["runs"]
        ):
            raise ValueError("Expected an unranked quick-split latency study")
        for row in d["runs"]:
            key = (d["protocol"], *(row[k] for k in KEY))
            a, b = (_trial(record, limit) for record in row["trials"])
            if (
                key in lookup
                or type(row["seed"]) is not int
                or a["samples"] != b["samples"]
                or row["both_below_limit"] is not (max(a["p99_ms"], b["p99_ms"]) < limit)
            ):
                raise ValueError("Inconsistent or duplicate latency study")
            lookup[key] = (d, row, [a, b])
    return lookup


def take(lookup, dataset, row):
    key = (dataset["protocol"], *(row[k] for k in KEY))
    if key not in lookup:
        return {}
    study, source, trials = lookup.pop(key)
    if any(study[k] != dataset[k] for k in IDENTITY) or any(
        row[k] != source[k] for k in ("policy_sha256", "checkpoint_sha256")
    ):
        raise ValueError("Timing study and development observations refer to different inputs")
    return {"latency_trials": trials}
