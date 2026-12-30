"""Bind nominal learning comparisons to public replay histories without exposing motion IDs."""

import math
from itertools import pairwise
from statistics import fmean

from .catalog import FULL, for_scope
from .compare import RULES, read
from .failure_timing import ENVIRONMENT, SOURCES
from .nominations import valid_digest
from .recipe_consistency import MINIMUM_MM

METRICS = ("mpjpe_mm", "root_xy_cm")
HASHES = ("checkpoint_sha256", "policy_sha256")


def _check(condition):
    if not condition:
        raise ValueError("Inconsistent nominal progress, save identity or shared population")


def _count(n):
    _check(type(n) is int and n >= 0)
    return n


def _vector(values, size):
    _check(isinstance(values, list) and len(values) == size)
    return [_count(n) for n in values]


def _means(d, stages, common):
    for metric in METRICS:
        v = d[metric]
        _check(isinstance(v, list) and len(v) == stages)
        for x in v:
            _check(type(x) in (int, float) and 0 <= x < math.inf if common else x is None)
    if stages == 3:
        a, b, c = d["mpjpe_mm"]
        fraction = d["first_fraction"]
        if common and a > c:
            _check(type(fraction) in (int, float) and math.isclose(fraction, (a - b) / (a - c)))
        else:
            _check(fraction is None)


def _population(data, sizes, clips):
    """Check all forwarded fields and return additive counts and error totals for source reconciliation."""
    seeds, stages = sizes
    measures = set(METRICS)
    if stages == 3:
        measures.add("first_fraction")
    _check(
        data.keys()
        == measures
        | ({"minimum_mm"} if "minimum_mm" in data else set())
        | {
            "clips",
            "common",
            "initial_failure_counts",
            "always_better",
            "always_worse",
            "better_seed_counts",
            "runs",
        }
    )
    n = _count(data["common"])
    _check(_count(data["clips"]) == clips and n <= clips and len(data["runs"]) == seeds)
    _means(data, stages, n)
    initial = _vector(data["initial_failure_counts"], seeds + 1)
    better = _vector(data["better_seed_counts"], seeds + 1)
    worse = _count(data["always_worse"])
    _check(sum(initial) == clips and sum(better) == n and better[-1] == _count(data["always_better"]))
    _check(n <= initial[0] and worse <= better[0])
    counts = [n, *initial, *better, worse]
    if "minimum_mm" in data:
        minimum = data["minimum_mm"]
        _check(minimum.keys() == set(map(str, MINIMUM_MM)))
        previous = better[-1], worse
        for k in MINIMUM_MM:
            pair = _vector(minimum[str(k)], 2)
            _check(all(a <= b for a, b in zip(pair, previous, strict=True)))
            counts.extend(pair)
            previous = pair
    sums, lower, higher, first = [], [], [], []
    total_lost = 0
    for run in data["runs"]:
        _check(run.keys() == measures | {"failed", "lost", "recovered", "directions"})
        _means(run, stages, n)
        failed = _vector(run["failed"], stages)
        lost = _vector(run["lost"], stages - 1)
        recovered = _vector(run["recovered"], stages - 1)
        total_lost += sum(lost)
        first.append(failed[0])
        for (a, b), added, removed in zip(pairwise(failed), lost, recovered, strict=True):
            _check(a + added - removed == b and a + added <= clips - n and removed <= a)
        directions = run["directions"]
        if stages == 3:
            _check(isinstance(directions, list) and len(directions) == 3)
            directions = [i for row in directions for i in _vector(row, 3)]
        else:
            directions = _vector(directions, 3)
        _check(sum(directions) == n)
        lower.append(directions[0])
        higher.append(directions[-1])
        counts.extend([*failed, *lost, *recovered, *directions])
        sums.extend(x * n if n else 0 for k in METRICS for x in run[k])
    _check(initial[0] - n <= total_lost)
    for histogram, per_seed, total in ((initial, first, clips), (better, lower, n)):
        _check(sum(i * v for i, v in enumerate(histogram)) == sum(per_seed))
        _check(histogram[-1] <= min(per_seed) <= max(per_seed) <= total - histogram[0])
    _check(sum(higher) - (seeds - 1) * n <= worse <= min(higher))
    if n:
        for metric in METRICS:
            for i, value in enumerate(data[metric]):
                _check(math.isclose(value, fmean(r[metric][i] for r in data["runs"]), rel_tol=1e-10))
    return counts, sums


def _populations(d, sizes, spec):
    counts, sums = _population(d["all"], sizes, spec.clips)
    if spec != FULL:
        _check("sources" not in d)
        return {"all": d["all"]}
    _check(d["sources"].keys() == SOURCES.keys())
    parts = [_population(d["sources"][k], sizes, n) for k, (n, _) in SOURCES.items()]
    for expected, components in zip(counts, zip(*(p[0] for p in parts), strict=True), strict=True):
        _check(expected == sum(components))
    for expected, components in zip(sums, zip(*(p[1] for p in parts), strict=True), strict=True):
        _check(math.isclose(expected, sum(components), rel_tol=1e-9))
    return {"all": d["all"], "sources": d["sources"]}


def _point(p, run, failed, ranked):
    index = _count(p["save"])
    _check(1 <= index <= _count(p["saves"]) == run["saved"])
    _check(p["stage"] in ("nominal", "final") and all(valid_digest(p[k]) for k in HASHES))
    trace = run["nominal_trace"]
    stamp = trace[index - 1]
    _check(type(p["seconds"]) in (float, int) and p["seconds"] == stamp["seconds"])
    _check(stamp["full_nominal"] and stamp["failure_floor"] == failed)
    last = index == run["saved"]
    if last:
        _check(all(run[k] == p[k] for k in HASHES))
    first_pass = not failed and all(r["failure_floor"] for r in trace[: index - 1])
    if ranked:
        manifest, point = ranked
        name = point["run"]
        proof = manifest.get("first_passes", {}).get(name)
        if first_pass and not last and proof:
            _check(proof["seconds"] == p["seconds"] and all(proof[k] == p[k] for k in HASHES))
    return (
        "Last save"
        if last
        else "First pass"
        if first_pass
        else "First save"
        if index == 1
        else "Earlier save"
    )


def save_label(names, series, index):
    """A point can be the first certified pass for only some seeds."""
    if len(set(names)) == 1 and names[0] != "Earlier save":
        return names[0]
    positions = {points[index]["save"] for points in series}
    if len(positions) == 1:
        return f"Save {positions.pop()}"
    return "Earlier saves"


def _study(data, source, ranked):
    _check(data["schema"] == "g1-nominal-progress-v1" and data["diagnostic_only"] is True)
    _check(source and all(data[k] == source[k] for k in ENVIRONMENT))
    series = data["series"]
    _check(isinstance(series, list) and 1 <= len(series) <= len(RULES["formal_seeds"]))
    stages = len(series[0])
    _check(stages in (2, 3) and all(len(s) == stages for s in series))
    checked = _populations(data, (len(series), stages), for_scope(data["scope"]))
    policies = {(r["method"], r["recipe"], r["seed"]): r for r in source["runs"]}
    method = series[0][0]["method"]
    recipes = [p["recipe"] for p in series[0]]
    separate = recipes == ["official", "budget30"]
    _check(separate or len(set(recipes)) == 1)
    seeds, stamps, names = [], [], []
    for points, outcomes in zip(series, data["all"]["runs"], strict=True):
        seed = points[0]["seed"]
        _check(seed in RULES["formal_seeds"] and (not seeds or seeds[-1] < seed))
        seeds.append(seed)
        labels, times = [], []
        for i, p in enumerate(points):
            key = method, recipes[i], seed
            _check(
                type(p["seed"]) is int and (p["method"], p["recipe"], p["seed"]) == key and key in policies
            )
            proof = ranked.get((data["scope"], *key))
            labels.append(_point(p, policies[key], outcomes["failed"][i], proof))
            times.append(p["seconds"])
        if separate:
            _check(labels == ["Last save", "Last save"])
        else:
            _check(all(a < b for a, b in pairwise(times)))
        _check(labels[-1] == "Last save")
        stamps.append(times)
        names.append(labels)
    labels = (
        ["Official", "Budget30"]
        if separate
        else [save_label(group, series, i) for i, group in enumerate(zip(*names, strict=True))]
    )
    return dict(method=method, recipe=recipes[-1], seeds=seeds, labels=labels, times=stamps, **checked)


def attach(paths, datasets, sources, ranked):
    from . import late_view, shared_gain_view

    seen = set()
    studies, followups = [], []
    for path in paths:
        try:
            data = read(path)
            if data.get("schema") in (late_view.SCHEMA, shared_gain_view.SCHEMA):
                followups.append(data)
                continue
            scope = data["scope"]
            item = _study(data, sources.get(scope), ranked or {})
            key = (
                scope,
                item["method"],
                item["recipe"],
                tuple(item["seeds"]),
                tuple(map(tuple, item["times"])),
            )
            _check(key not in seen)
            seen.add(key)
            datasets[scope].setdefault("progress", []).append(item)
            studies.append((item, data, sources[scope]))
        except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as error:
            raise ValueError("Invalid nominal progress record") from error
    for data in followups:
        try:
            if data["schema"] == shared_gain_view.SCHEMA:
                shared_gain_view.attach(data, studies, datasets, ranked)
            else:
                late_view.attach(data, studies)
        except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as error:
            raise ValueError("Invalid checkpoint follow-up") from error
