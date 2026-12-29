"""Nominal failures shared across three Full-323K trackers and three seeds."""

import json
from collections import Counter

import numpy as np

from . import failure_overlap
from . import failure_timing as timing
from .compare import read
from .nominations import valid_digest

SCHEMA = "full323k-shared-failures-v1"
METHODS = ("xmimic", "mimicnow", "partymimic")
ENVIRONMENT = (*timing.ENVIRONMENT, "horizon_steps")


def _policy_groups(groups):
    if (
        not isinstance(groups, list)
        or len(groups) != 3
        or any(not isinstance(g, list) or len(g) != 3 for g in groups)
        or any(not valid_digest(k) for g in groups for k in g)
        or len({k for g in groups for k in g}) != 9
    ):
        raise ValueError("Expected three groups of three distinct Full-323K policies")
    return groups


def collect(store, paths, cohorts):
    if len(paths) != 9 or len(cohorts) != 3:
        raise ValueError("Expected three replays per tracker and three overlap reports")
    groups = _policy_groups([c.get("policies") if isinstance(c, dict) else None for c in cohorts])
    # Keep the exact durations private and group them only after alignment.
    count = sum(n for n, _ in timing.SOURCES.values())
    matrix = np.empty((count, 11), dtype=np.int8)
    lengths = np.empty(count, dtype=np.int32)
    sources = list(timing.SOURCES)
    records = []
    for column, path in enumerate(paths):
        obs = {}
        record = timing.collect(store, path, observations=obs)
        if len(obs) != count or record["policy_sha256"] != groups[column // 3][column % 3]:
            raise ValueError("Mismatched Full-323K replay selection or policy order")
        records.append(record)
        for i in range(count):
            source, length, outcomes = obs[i]
            index = sources.index(source)
            if column == 0:
                matrix[i, :2] = index, timing.duration_band(length)
                lengths[i] = length
            elif matrix[i, 0] != index or lengths[i] != length:
                raise ValueError("Different reference source or length across trackers")
            matrix[i, column + 2] = outcomes["nominal"]
        del obs

    patterns, totals = np.unique(matrix, axis=0, return_counts=True)
    bins = {key: [] for key in sources}
    for (source, *outcomes), n in zip(patterns.tolist(), totals.tolist(), strict=True):
        bins[sources[source]].append([*outcomes, n])
    data = {
        "schema": SCHEMA,
        "diagnostic_only": True,
        **{k: records[0][k] for k in ENVIRONMENT},
        "policies": groups,
        "sources": bins,
    }
    checked(data, cohorts, records)
    return data


def _source(rows, margins):
    if not isinstance(rows, list) or not rows:
        raise ValueError("Missing joint tracker outcomes")
    n = len(timing.HORIZONS)
    # Index n is the whole motion. Earlier indices are inclusive fixed windows.
    tables = [[[0] * 8 for _ in range(3)] for _ in range(n + 1)]
    projections = [Counter() for _ in METHODS]
    previous = None
    for row in rows:
        if not isinstance(row, list) or len(row) != 11 or any(type(v) is not int for v in row):
            raise ValueError("Invalid tracker failure intervals")
        group, *outcomes, count = row
        if (
            not 0 <= group <= n
            or any(t < -1 or t > group for t in outcomes)
            or count <= 0
            or (previous is not None and previous >= row[:-1])
        ):
            raise ValueError("Invalid or duplicate tracker failure combination")
        previous = row[:-1]
        triplets = [outcomes[i : i + 3] for i in (0, 3, 6)]
        for projection, seeds in zip(projections, triplets, strict=True):
            projection[group, *seeds] += count
        for horizon in (*range(group), n):
            votes = [sum(0 <= t <= horizon for t in seeds) for seeds in triplets]
            for cutoff, hist in enumerate(tables[horizon], 1):
                mask = sum(1 << m for m, v in enumerate(votes) if v >= cutoff)
                hist[mask] += count
    for projection, expected in zip(projections, margins, strict=True):
        if [[*key, v] for key, v in sorted(projection.items())] != expected:
            raise ValueError("Joint failures disagree with a three-seed overlap table")
    return {"full": tables[-1], "windows": tables[:-1]}


def checked(data, cohorts, records):
    if len(records) != 9 or len(cohorts) != 3:
        raise ValueError("Expected nine complete policies and three overlap reports")
    for m, cohort in enumerate(cohorts):
        failure_overlap.checked(cohort, records[3 * m : 3 * m + 3])
    for key in timing.SOURCES:
        schedules = {tuple(b["planned"] for b in r["profiles"]["nominal"][key]) for r in records}
        if len(schedules) != 1:
            raise ValueError("Different reference schedules across trackers")
    if (
        not isinstance(data, dict)
        or data.keys() != {"schema", "diagnostic_only", *ENVIRONMENT, "policies", "sources"}
        or data["schema"] != SCHEMA
        or data["diagnostic_only"] is not True
        or any(r[k] != data[k] for r in records for k in ENVIRONMENT)
        or data["policies"] != [c["policies"] for c in cohorts]
        or len({r["policy_sha256"] for r in records}) != 9
        or not isinstance(data["sources"], dict)
        or data["sources"].keys() != timing.SOURCES.keys()
    ):
        raise ValueError("Incompatible Full-323K tracker comparison")
    return {
        key: _source(rows, [c["profiles"]["nominal"][key] for c in cohorts])
        for key, rows in data["sources"].items()
    }


def attach(data, policies, overlaps):
    groups = _policy_groups(data.get("policies"))
    if any(k not in policies for g in groups for k in g):
        raise ValueError("Missing policies for the shared failure analysis")
    cohorts = []
    for method, group in zip(METHODS, groups, strict=True):
        found = [c for c in overlaps if c["policies"] == group]
        rows = [policies[k][1] for k in group]
        if (
            len(found) != 1
            or [r["seed"] for r in rows] != [1, 2, 3]
            or any(r["method"] != method or r["recipe"] != "official" for r in rows)
            or any("shared_failures" in r for r in rows)
        ):
            raise ValueError("Expected one overlap per Official tracker in the specified order")
        cohorts.append(found[0])
    records = [policies[k][0] for g in groups for k in g]
    policies[groups[0][0]][1]["shared_failures"] = checked(data, cohorts, records)


def publish(args):
    data = collect(args.store, args.replays, [read(p) for p in args.overlaps])
    with args.out.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    return {"policies": 9, "out": str(args.out)}
