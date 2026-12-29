"""Validate paired starts against released final policies and omit all private clip labels."""

import re

from . import start_population
from .catalog import FULL
from .compare import RULES, read
from .start_probe import HORIZONS, METHODS, SCHEMA

TIMES = tuple(map(str, HORIZONS))
CELLS = ("low_only", "reference_only", "both", "neither")
INTERSECTION = ("low", "reference", "low_only", "reference_only")


def _counts(row, names, n):
    values = {k: row.get(k) for k in names}
    if any(type(v) is not int or not 0 <= v <= n for v in values.values()):
        raise ValueError("Invalid paired count")
    return values


def _margins(point):
    return {
        "low": point["low_only"] + point["both"],
        "reference": point["reference_only"] + point["both"],
        "low_only": point["low_only"],
        "reference_only": point["reference_only"],
    }


def _trial(row, policy, count):
    if (
        not policy
        or set(row["steps"]) != set(TIMES)
        or any(row[k] != policy[k] for k in ("checkpoint_s", "checkpoint_sha256", "policy_sha256"))
        or any(not re.fullmatch("[a-f0-9]{64}", row[k]) for k in ("checkpoint_sha256", "policy_sha256"))
    ):
        raise ValueError("Different checkpoint or paired replay horizon")
    series = {}
    prev = {}
    for time in TIMES:
        p = _counts(row["steps"][time], CELLS, count)
        totals = _margins(p)
        now = {k: totals[k] for k in ("low", "reference")} | {
            "both": p["both"],
            "either": count - p["neither"],
        }
        if sum(p.values()) != count or any(v < prev.get(k, 0) for k, v in now.items()):
            raise ValueError("Inconsistent paired failure history")
        series[time] = p
        prev = now
    return {"seed": row["seed"], "steps": series}


def _method(block, name, lookup, count):
    trials = block["trials"]
    if (
        any(type(t["seed"]) is not int for t in trials)
        or sorted(t["seed"] for t in trials) != RULES["formal_seeds"]
        or set(block["consistent"]) != set(TIMES)
    ):
        raise ValueError("Expected three matched policies per method")
    rows = [_trial(t, lookup.get((name, t["seed"])), count) for t in sorted(trials, key=lambda t: t["seed"])]
    consistent = {}
    prev = {}
    for time in TIMES:
        p = _counts(block["consistent"][time], INTERSECTION, count)
        by_seed = [_margins(r["steps"][time]) for r in rows]
        for k, v in p.items():
            values = [q[k] for q in by_seed]
            if not sum(values) - (len(values) - 1) * count <= v <= min(values):
                raise ValueError("Impossible intersection across start conditions")
        for a, b in (("low", "reference"), ("reference", "low")):
            if p[a] < prev.get(a, 0) or p[a + "_only"] > min(p[a], count - p[b]):
                raise ValueError("Inconsistent cross-seed start outcomes")
        consistent[time] = p
        prev = p
    return {"trials": rows, "consistent": consistent}


def attach(paths, datasets, sources):
    """Different recipes may be shown together only for identical recording pairs."""
    match = None
    paired, followups = {}, []
    for path in paths:
        if FULL.scope not in sources:
            raise ValueError("Paired starts need matching Full-323K development results")
        report = read(path)
        if report.get("schema") == start_population.SCHEMA:
            followups.append(report)
            continue
        dev = sources[FULL.scope]
        recipe, count = report["recipe"], report["pairs"]
        studies = datasets[FULL.scope].setdefault("starts", {})
        key = count, report.get("selection_sha256")
        if (
            report["schema"] != SCHEMA
            or report["diagnostic_only"] is not True
            or report["protocol"] != FULL.protocol
            or report["profile"] != "nominal"
            or report["primary_step"] != HORIZONS[-1]
            or report["control_hz"] != 50
            or type(count) is not int
            or not 0 < count <= FULL.clips // 2
            or recipe not in ("official", "budget30")
            or recipe in studies
            or set(report["methods"]) != set(METHODS)
            or not re.fullmatch("[a-f0-9]{64}", key[1] or "")
            or match is not None
            and match != key
            or any(dev[k] != report["runtime"][k] for k in ("xml_sha256", "mujoco", "ort"))
        ):
            raise ValueError("Incompatible or duplicate paired start experiment")
        match = key
        lookup = {(r["method"], r["seed"]): r for r in dev["runs"] if r["recipe"] == recipe}
        studies[recipe] = {
            "pairs": count,
            "methods": {m: _method(report["methods"][m], m, lookup, count) for m in METHODS},
        }
        paired[recipe] = report
    if followups:
        _populations(followups, paired, datasets[FULL.scope], sources[FULL.scope]["runs"])


def _populations(followups, paired, dataset, runs):
    seen = set()
    denominators = None
    for item in followups:
        digest = item["policy_sha256"]
        matches = [
            row for raw, row in zip(runs, dataset["runs"], strict=True) if raw["policy_sha256"] == digest
        ]
        if len(matches) != 1 or "failure_timing" not in matches[0] or digest in seen:
            raise ValueError("Missing or duplicate complete start population replay")
        seen.add(digest)
        row = matches[0]
        recipe, method, seed = row["recipe"], row["method"], row["seed"]
        if recipe not in paired or method not in METHODS or seed not in RULES["formal_seeds"]:
            raise ValueError("Missing paired policy for full population")
        study = paired[recipe]
        trial = next(t for t in study["methods"][method]["trials"] if t["seed"] == seed)
        windows = start_population.checked(
            item, study, trial, row["failure_timing"]["nominal"]["motion_decode"]
        )
        sizes = {
            (g, t): (v["clips"], v["recordings"]) for g, b in item["groups"].items() for t, v in b.items()
        }
        if denominators is not None and sizes != denominators:
            raise ValueError("Different start populations between policies")
        denominators = sizes
        dataset["starts"][recipe].setdefault("population", []).append(
            {"method": method, "seed": seed, "windows": windows}
        )
