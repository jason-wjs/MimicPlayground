"""Reconcile paired nominal P95 thresholds with a six-policy replay intersection."""

import math

from . import final_pairs, recipe_strata
from .compare import RULES

GROUPS = len(recipe_strata.HEIGHT) * len(recipe_strata.DURATION)
SEEDS = RULES["formal_seeds"]


def _check(ok):
    if not ok:
        raise ValueError("Inconsistent pose tail comparison")


def _read(rows, common):
    _check(isinstance(rows, list))
    result = [[0, [0, 0, 0], [0, 0, 0], [0, 0, 0]] for _ in range(GROUPS)]
    margins = [[[0] * 4 for _ in SEEDS] for _ in range(GROUPS)]
    previous = []
    for row in rows:
        _check(isinstance(row, list) and len(row) == 5 and all(type(v) is int for v in row))
        group, *outcomes, n = row
        _check(0 <= group < GROUPS and all(0 <= v <= 3 for v in outcomes) and n > 0)
        _check(row[:-1] > previous)
        previous = row[:-1]
        result[group][0] += n
        for i, code in enumerate(outcomes):
            margins[group][i][code] += n
        for code in (1, 2, 3):
            if votes := outcomes.count(code):
                result[group][code][votes - 1] += n
    _check(sum(r[0] for r in result) == common)
    return result, margins


def _exceed(row):
    _, x, p, both = row
    return x + both, p + both, both, x + p + both


def counts(data):
    """Group motions that exceed only on the candidate, only on the baseline or on both."""
    n = data["common"]
    a, p95 = _read(data["p95"], n)
    b, fixed = _read(data["fixed25"], n)
    _check([r[0] for r in a] == [r[0] for r in b])
    for i, row in enumerate(data["pairs"]):
        reference = row["p95_mm"][1]
        for left, right in zip(p95, fixed, strict=True):
            x, y = _exceed(left[i]), _exceed(right[i])
            # Raising a common threshold cannot add exceedances for either side or their union.
            _check(
                x == y
                if reference == 25
                else all(a >= b if reference < 25 else a <= b for a, b in zip(x, y, strict=True))
            )
        m = row["common"]
        for table, cutoff in ((p95, reference), (fixed, 25)):
            totals = list(map(sum, zip(*[r[i] for r in table], strict=True)))
            for value, hits in zip(row["p95_mm"], _exceed(totals)[:2], strict=True):
                # Linear interpolation uses the two neighbors of rank .95*(m-1).
                # Allow at most m-n omitted observations on the all-seed intersection.
                if value <= cutoff:
                    _check(hits <= (m - 1 + 19) // 20)
                else:
                    _check(hits >= (m - 1) // 20 + 1 - (m - n))
    return {"p95": a, "fixed25": b}


def checked(data, panel, ranked, comparisons):
    """Use the same three two-policy thresholds and the same six final policies as the board."""
    _check(data["schema"] == "g1-pose-tail-v1" and data["diagnostic_only"] is True)
    _check(panel["cohort"] == "comparison" and panel.get("conditions"))
    _check(all(panel[k] == data[k] for k in ("recipe", "scope", "clips")))
    names = data["methods"]
    _check(isinstance(names, list) and len(names) == 2 and all(type(k) is str for k in names))
    candidate, baseline = names
    _check(baseline == panel["baseline"] and candidate in comparisons and candidate != baseline)
    keys = [(panel["scope"], m, panel["recipe"], s) for s in SEEDS for m in names]
    _, digest, _ = final_pairs.resolve(ranked, keys)
    _check(digest == data["policies_sha256"])
    matches = [p for p in panel["conditions"]["method_pairs"] if set(p["methods"]) == set(names)]
    _check(len(matches) == 1)
    common = data["common"]
    _check(type(common) is int and common == matches[0]["profiles"]["nominal"]["failures"][0][0])
    pairs = data["pairs"]
    seeds = comparisons[candidate]["seeds"]
    _check(isinstance(pairs, list) and len(pairs) == len(seeds) == len(SEEDS))
    for i, row, source in zip(SEEDS, pairs, seeds, strict=True):
        result = source["profiles"]["nominal"]
        _check(type(row["seed"]) is int and row["seed"] == source["seed"] == i)
        _check(type(row["common"]) is int and common <= row["common"] == result["common_success"])
        values = row["p95_mm"]
        _check(isinstance(values, list) and len(values) == 2)
        for value, side in zip(values, ("candidate", "baseline"), strict=True):
            _check(type(value) in (float, int) and math.isfinite(value) and value >= 0)
            _check(value == result["paired"][side]["p95_mpjpe_mm"])
    return {"methods": names, "common": common, "p95_mm": [row["p95_mm"] for row in pairs], **counts(data)}
