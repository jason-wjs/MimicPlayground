"""Verify two first-pass comparisons and collapse their joint motion counts for the explorer."""

import json
import math

from . import final_pairs, recipe_strata
from .compare import RULES
from .recipe_consistency import MINIMUM_MM

SCHEMA = "g1-shared-gains-v1"
SEEDS = RULES["formal_seeds"]
WIDTH = 2 * len(MINIMUM_MM) + 1


def _check(ok):
    if not ok:
        raise ValueError("Inconsistent gains across trackers")


def _margins(population):
    low, high = zip(*(population["minimum_mm"][str(k)] for k in MINIMUM_MM), strict=True)

    def bands(totals):
        return [n - m for n, m in zip(totals, (*totals[1:], 0), strict=True)]

    return [*reversed(bands(low)), population["common"] - low[0] - high[0], *bands(high)]


def _collapse(rows, width):
    cells = [[0] * 3 for _ in range(3)]
    index = [0 if i < width else 2 if i >= WIDTH - width else 1 for i in range(WIDTH)]
    for i, row in enumerate(rows):
        for j, count in enumerate(row):
            cells[index[i]][index[j]] += count
    return cells


def _verify_bins(rows):
    _check(isinstance(rows, list) and len(rows) == WIDTH)
    _check(all(isinstance(r, list) and len(r) == WIDTH for r in rows))
    _check(all(type(v) is int and v >= 0 for row in rows for v in row))


def _strata(data):
    groups = data["duration_height"]
    _check(
        isinstance(groups, list) and len(groups) == len(recipe_strata.DURATION) * len(recipe_strata.HEIGHT)
    )
    totals = [[0] * WIDTH for _ in range(WIDTH)]
    result = {str(k): {"lower": [], "higher": []} for k in MINIMUM_MM}
    for group in groups:
        _check(isinstance(group, dict) and set(group) == {"clips", "bins"})
        bins = group["bins"]
        _verify_bins(bins)
        common = sum(map(sum, bins))
        _check(type(group["clips"]) is int and common <= group["clips"])
        for i, row in enumerate(bins):
            for j, n in enumerate(row):
                totals[i][j] += n
        for width, minimum in enumerate(reversed(MINIMUM_MM), 1):
            table = _collapse(bins, width)
            for key, k in (("lower", 0), ("higher", 2)):
                result[str(minimum)][key].append(
                    [common, sum(table[k]), sum(row[k] for row in table), table[k][k]]
                )
    _check(totals == data["bins"] and sum(r["clips"] for r in groups) == data["clips"])
    return result


def _means(means, population, common):
    _check(isinstance(means, dict) and set(means) == {"mpjpe_mm", "root_xy_cm"})
    for metric in ("mpjpe_mm", "root_xy_cm"):
        pairs = means[metric]
        _check(isinstance(pairs, list) and len(pairs) == len(SEEDS))
        for pair, trial in zip(pairs, population["runs"], strict=True):
            _check(isinstance(pair, list) and len(pair) == 2)
            for value, original in zip(pair, trial[metric], strict=True):
                _check(type(value) in (float, int) and math.isfinite(value) and value >= 0)
                subtotal, total = value * common, original * population["common"]
                _check(
                    math.isclose(subtotal, total, rel_tol=1e-10)
                    or common < population["common"]
                    and subtotal < total
                )


def attach(data, studies, groups, ranked):
    """The row and column margins cannot exceed those on each larger six-policy set."""
    _check(data["schema"] == SCHEMA and data["diagnostic_only"] is True)
    names, scope, recipe = data["methods"], data["scope"], data["recipe"]
    _check(isinstance(names, list) and len(names) == len(set(names)) == len(data["series"]) == 2)
    _check(data["minimum_mm"] == list(MINIMUM_MM))
    n, common = data["clips"], data["common"]
    _check(type(n) is int and type(common) is int and 0 <= common <= n)
    rows = data["bins"]
    _verify_bins(rows)
    _check(sum(map(sum, rows)) == common)
    means = data["means"]
    _check(len(means) == 2 if common else means is None)
    times, total = [], 0
    for i, name in enumerate(names):
        matches = [
            item
            for item, original, _ in studies
            if item["method"] == name
            and item["recipe"] == recipe
            and original["scope"] == scope
            and item["seeds"] == SEEDS
            and item["labels"] == ["First pass", "Last save"]
            and json.dumps(original["series"], sort_keys=True)
            == json.dumps(data["series"][i], sort_keys=True)
        ]
        _check(len(matches) == 1)
        study = matches[0]
        times.append(study["times"])
        pop = study["all"]
        _check(pop["clips"] == n and all(r["failed"][0] == 0 for r in pop["runs"]))
        total += pop["common"]
        axis = rows if not i else zip(*rows, strict=True)
        _check(all(sum(row) <= limit for row, limit in zip(axis, _margins(pop), strict=True)))
        if common:
            _means(means[i], pop, common)
    _check(total - n <= common)
    keys = [(scope, m, recipe, s) for m in names for s in SEEDS]
    _, digest, _ = final_pairs.resolve(ranked, keys)
    _check(data["policies_sha256"] == digest)
    target = groups[scope].setdefault("shared_gains", [])
    _check(all(x["recipe"] != recipe or set(x["methods"]) != set(names) for x in target))
    extra = {"duration_height": _strata(data)} if "duration_height" in data else {}
    target.append(
        {
            **extra,
            "recipe": recipe,
            "methods": names,
            "common": common,
            "clips": n,
            "means": means,
            "times": times,
            "tables": {str(k): _collapse(rows, len(MINIMUM_MM) - i) for i, k in enumerate(MINIMUM_MM)},
        }
    )
