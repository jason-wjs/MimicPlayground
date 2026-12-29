"""Count the same Full motion once across three policies, with a shared horizon."""

import json
from collections import Counter

from . import failure_timing as timing
from .nominations import valid_digest
from .sim import PROFILES

SCHEMA = "full323k-failure-overlap-v1"


def collect(store, paths):
    if len(paths) != 3:
        raise ValueError("Expected three complete replays in formal seed order")
    # Reduce each replay separately so only one full set of metric rows is live.
    observations = [{}, {}, {}]
    records = [
        timing.collect(store, path, observations=obs) for path, obs in zip(paths, observations, strict=True)
    ]
    first = records[0]
    profiles = first["profiles"].keys()
    if any(r["profiles"].keys() != profiles for r in records):
        raise ValueError("All policies must cover the same conditions")
    bins = {p: {k: Counter() for k in timing.SOURCES} for p in profiles}
    count = sum(n for n, _ in timing.SOURCES.values())
    if any(len(obs) != count for obs in observations):
        raise ValueError("Unexpected motion count")
    for i in range(count):
        triplet = [obs[i] for obs in observations]
        source, length, _ = triplet[0]
        if any(row[:2] != (source, length) for row in triplet):
            raise ValueError("Mismatched motion order or duration")
        group = timing.duration_band(length)
        for p in profiles:
            bins[p][source][group, *(r[2][p] for r in triplet)] += 1
    joint = {
        "schema": SCHEMA,
        "diagnostic_only": True,
        **{k: first[k] for k in (*timing.ENVIRONMENT, "horizon_steps")},
        "policies": [r["policy_sha256"] for r in records],
        "profiles": {
            p: {k: [[*band, n] for band, n in sorted(counts.items())] for k, counts in tables.items()}
            for p, tables in bins.items()
        },
    }
    checked(joint, records)
    return joint


def _source(rows, tables):
    """Check each seed's marginal table before reducing into the display windows."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a joint failure histogram")
    n = len(timing.HORIZONS)
    result = {"full": [0] * 4, "windows": [[0] * 4 for _ in range(n)]}
    margins = [Counter() for _ in range(3)]
    last = None
    for row in rows:
        if not isinstance(row, list) or len(row) != 5 or any(type(t) is not int for t in row):
            raise ValueError("Invalid failure interval or count")
        group, *outcomes, count = row
        if (
            not 0 <= group <= n
            or any(t < -1 or t > group for t in outcomes)
            or count <= 0
            or (last is not None and row[:-1] <= last)
        ):
            raise ValueError("Impossible or out-of-order failure pattern")
        last = row[:-1]
        for margin, interval in zip(margins, outcomes, strict=True):
            margin[group, interval] += count
        result["full"][sum(t >= 0 for t in outcomes)] += count
        for h in range(group):
            result["windows"][h][sum(0 <= t <= h for t in outcomes)] += count
    for table, margin in zip(tables, margins, strict=True):
        for i, b in enumerate(table):
            falls = b["falls"]
            if (b["clips"], b["planned"]) != (tables[0][i]["clips"], tables[0][i]["planned"]):
                raise ValueError("Different reference schedules across seeds")
            if margin[i, -1] != b["clips"] - sum(falls) or any(
                margin[i, j] != v for j, v in enumerate(falls)
            ):
                raise ValueError("Joint pattern disagrees with a single-seed failure interval")
    return result


def checked(data, records):
    if len(records) != 3:
        raise ValueError("Expected three single-seed timing reports")
    for report in records:
        timing.checked(report)
    env = (*timing.ENVIRONMENT, "horizon_steps")
    if (
        not isinstance(data, dict)
        or data.keys() != {"schema", "diagnostic_only", *env, "policies", "profiles"}
        or data["schema"] != SCHEMA
        or data["diagnostic_only"] is not True
        or any(r[k] != data[k] for r in records for k in env)
        or data["policies"] != [r["policy_sha256"] for r in records]
        or len(set(data["policies"])) != 3
        or not isinstance(data["profiles"], dict)
        or set(data["profiles"]) not in ({"nominal"}, set(PROFILES))
    ):
        raise ValueError("Incompatible three-seed failure comparison")
    result = {}
    for p, blocks in data["profiles"].items():
        if (
            not isinstance(blocks, dict)
            or blocks.keys() != timing.SOURCES.keys()
            or any(p not in r["profiles"] for r in records)
        ):
            raise ValueError("Missing source or condition in failure comparison")
        result[p] = {
            key: _source(rows, [r["profiles"][p][key] for r in records]) for key, rows in blocks.items()
        }
    return result


def attach(data, policies):
    digests = data.get("policies")
    if (
        not isinstance(digests, list)
        or len(digests) != 3
        or any(not valid_digest(k) or k not in policies for k in digests)
    ):
        raise ValueError("Missing single-seed timing evidence for overlap")
    records, rows = zip(*(policies[k] for k in digests), strict=True)
    if (
        [r["seed"] for r in rows] != [1, 2, 3]
        or len({(r["method"], r["recipe"]) for r in rows}) != 1
        or any("failure_overlap" in r for r in rows)
    ):
        raise ValueError("Expected one method and recipe in formal seed order")
    result = checked(data, records)
    # Store one copy. The explorer displays it only when all three seeds are selected.
    rows[0]["failure_overlap"] = result


def publish(args):
    record = collect(args.store, args.replays)
    with args.out.open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write("\n")
    return {"profiles": list(record["profiles"]), "out": str(args.out)}
