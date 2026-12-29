"""Validate matched sensitivity counts independently of the private replay rows."""

import re

from . import recipe_consistency, recipe_draws
from .catalog import BONES
from .compare import read
from .nominations import valid_digest
from .study_view import _integer, _value

FILES = {"g1.py", "sim.py", "evaluate.py", "shards.py", "nabla.py", "recipe_draw_replay.py"}
ORDER = recipe_draws.ORDER


def _fields(obj, fields):
    if not isinstance(obj, dict) or set(obj) != set(fields):
        raise ValueError("Unexpected dynamics study fields")


def _counts(counts, size):
    if not isinstance(counts, list) or len(counts) != size:
        raise ValueError("Invalid paired count vector")
    return [_integer(n) for n in counts]


def _group(group, n):
    _fields(group, ("certain", "possible", "complete", "per_draw", "patterns"))
    bins = group["patterns"]
    if not isinstance(bins, dict) or any(len(k) != 3 or set(k) - set(ORDER) for k in bins):
        raise ValueError("Invalid dynamics draw patterns")
    if sum(_integer(i, 1) for i in bins.values()) != n:
        raise ValueError("Every motion needs three dynamics outcomes")
    certain = sum(v for k, v in bins.items() if k.count("Y") >= 2)
    no = sum(v for k, v in bins.items() if k.count("N") >= 2)
    complete = sum(v for k, v in bins.items() if "U" not in k)
    if (
        _integer(group["certain"]) != certain
        or _integer(group["possible"]) != n - no
        or _integer(group["complete"]) != complete
        or not isinstance(group["per_draw"], list)
        or len(group["per_draw"]) != 3
    ):
        raise ValueError("Inconsistent matched outcome bounds")
    for i, counts in enumerate(group["per_draw"]):
        _fields(counts, ORDER)
        if any(_integer(counts[a]) != sum(v for k, v in bins.items() if k[i] == a) for a in ORDER):
            raise ValueError("Inconsistent single-draw counts")
    return [certain, no, n - certain - no]


def _failures(values, unknown):
    counts = _counts(values, 6)
    if max(counts) > unknown or sum(counts) < unknown:
        raise ValueError("Unfinished motion counts disagree with policy failures")
    return sum(counts)


def _repeat(repeat, n):
    _fields(repeat, ("classifications", "failures", "exact", "max_abs_mm", "p95_abs_mm"))
    cells = repeat["classifications"]
    if not isinstance(cells, list) or len(cells) != 2 or any(sum(_counts(row, 3)) != n for row in cells):
        raise ValueError("Invalid original-draw comparison")
    failed = _failures(repeat["failures"], cells[0][2] + cells[1][2])
    common = 12 * n - failed
    exact = _integer(repeat["exact"])
    p95, peak = repeat["p95_abs_mm"], repeat["max_abs_mm"]
    if exact + cells[0][1] + cells[1][0] > common:
        raise ValueError("Too few changed measurements for the repeated classifications")
    if common:
        if _value(p95) > _value(peak) or (peak == 0) != (exact == common):
            raise ValueError("Repeated errors disagree with exact repeats")
    elif peak is not None or p95 is not None:
        raise ValueError("Unexpected repeated errors without any completions")


def _sample(sample, dr):
    _fields(sample, ("pairs", "common", "pairs_sha256", "steps_per_policy", "steps", "height_mm"))
    n = _integer(sample["pairs"], 1)
    if (
        n != dr["minimum_mm"]["5"][1]
        or _integer(sample["common"]) != dr["common"]
        or n * 2 > dr["common"]
        or not valid_digest(sample["pairs_sha256"])
        or _integer(sample["steps_per_policy"], 2 * n) > BONES.frames - BONES.clips
    ):
        raise ValueError("Different matched motion selection")
    for k in ("steps", "height_mm"):
        values = sample[k]
        _fields(values, ("median", "p95", "max"))
        if not _value(values["median"]) <= _value(values["p95"]) <= _value(values["max"]):
            raise ValueError("Invalid matching gaps")
    return n


def _check(data, dr, manifest):
    runtime = data["runtime"]
    _fields(runtime, ("xml_sha256", "mujoco", "ort", "numpy", "implementation"))
    _fields(runtime["implementation"], FILES)
    if (
        any(runtime[k] != manifest[k] for k in ("xml_sha256", "mujoco", "ort"))
        or not all(map(valid_digest, runtime["implementation"].values()))
        or not isinstance(runtime["numpy"], str)
        or not re.fullmatch(r"[0-9][0-9a-zA-Z.+_-]{0,48}", runtime["numpy"])
    ):
        raise ValueError("Unexpected dynamics replay environment")
    n = _sample(data["sample"], dr)
    _repeat(data["repeat"], n)
    cases, controls = data["cases"], data["controls"]
    left, right = _group(cases, n), _group(controls, n)
    paired, failures = data["paired"], data["failures"]
    if (
        not isinstance(paired, list)
        or [sum(_counts(row, 3)) for row in paired] != left
        or list(map(sum, zip(*paired, strict=True))) != right
        or not isinstance(failures, list)
        or len(failures) != 3
    ):
        raise ValueError("Invalid case and control table")
    for i, values in enumerate(failures):
        _failures(values, sum(g["per_draw"][i]["U"] for g in (cases, controls)))
    remove = min(n - 1, (n + 19) // 20)
    return {
        "pairs": n,
        "paired": paired,
        **{k: {f: v for f, v in data[k].items() if f != "patterns"} for k in ("cases", "controls")},
        "bounds": recipe_draws.difference_bounds(paired, 0),
        "remove": remove,
        "sensitivity": recipe_draws.difference_bounds(paired, remove),
        "repeat": data["repeat"],
        "height_mm": data["sample"]["height_mm"],
        "steps": data["sample"]["steps"],
    }


def attach(paths, ranked):
    for path in paths:
        data = read(path)
        _fields(
            data,
            (
                "schema",
                "scope",
                "method",
                "policies_sha256",
                "sample",
                "runtime",
                "repeat",
                "cases",
                "controls",
                "paired",
                "failures",
            ),
        )
        if data["schema"] != recipe_draws.SCHEMA or data["scope"] != BONES.scope:
            raise ValueError("Expected a BONES dynamics study")
        policies, digest = recipe_consistency._policies(ranked, BONES.scope, data["method"])
        manifest, row, _ = policies[0]
        dr = row.get("recipe_pair", {}).get("consistency", {}).get("dr")
        if not dr or digest != data["policies_sha256"]:
            raise ValueError("Expected the original six-policy comparison")
        if "draws" in dr:
            raise ValueError("Duplicate dynamics study")
        # All paired rows share the one verified comparison object.
        dr["draws"] = _check(data, dr, manifest)
