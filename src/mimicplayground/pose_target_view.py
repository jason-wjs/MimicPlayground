"""Check hypothetical P95 reductions against each pair's measured error and sample size."""

import math

from .compare import RULES

GROUPS = {"below55": 1, "below75": 2, "all": 4}
SHIFTS = (1, 2, 5, 10)


def _check(ok):
    if not ok:
        raise ValueError("Inconsistent pose sensitivity study")


def _value(value):
    _check(type(value) in (float, int) and math.isfinite(value) and value >= 0)
    return value


def _step(step, observed, limit, zero, maximum):
    if zero > limit:
        _check(step is None)
        return
    _check(isinstance(step, dict) and step.keys() == {"amount", "p95_mm", "previous_mm"})
    n = step["amount"]
    _check(type(n) is int and 0 <= n and (maximum is None or n <= maximum))
    q = _value(step["p95_mm"])
    _check(zero <= q <= min(limit, observed))
    previous = step["previous_mm"]
    if not n:
        _check(previous is None and q == observed)
    else:
        _check(limit < _value(previous) <= observed)
        if maximum is None:
            _check(previous - q <= 0.1 + 1e-9 and observed - q <= n / 10 + 1e-9)


def _group(g, observed, limit):
    _check(g.keys() == {"selected", "above", "best_pair_mm", "zero_mm", "shifts_mm", "minimum", "uniform"})
    n, above = g["selected"], g["above"]
    _check(type(n) is int and type(above) is int and 0 <= above <= n)
    zero = _value(g["zero_mm"])
    _check(zero <= _value(g["best_pair_mm"]) <= observed)
    _step(g["minimum"], observed, limit, zero, n)
    _step(g["uniform"], observed, limit, zero, None)
    values = g["shifts_mm"]
    _check(isinstance(values, list) and len(values) == len(SHIFTS))
    prior, offset = observed, 0
    for mm, q in zip(SHIFTS, values, strict=True):
        _check(zero <= _value(q) <= prior and prior - q <= mm - offset + 1e-9)
        if step := g["uniform"]:
            _check((q <= limit) == (step["amount"] <= mm * 10))
            if step["amount"] == mm * 10:
                _check(step["p95_mm"] == q)
        prior, offset = q, mm
    if not n:
        _check(zero == observed)


def checked(data, tail):
    """Compare each two-policy group with its subset present on all six policies."""
    _check(data["schema"] == "g1-pose-target-v1" and data["diagnostic_only"] is True)
    _check(all(data[k] == tail[k] for k in ("scope", "recipe", "methods", "policies_sha256")))
    rows = data["rows"]
    _check(isinstance(rows, list) and len(rows) == len(RULES["formal_seeds"]))
    allowance = 1 + RULES["max_relative_increase"]["p95_mpjpe_mm"]
    for i, (row, pair) in enumerate(zip(rows, tail["pairs"], strict=True)):
        _check(row.keys() == {"seed", "common", "limit_mm", "groups"})
        _check(type(row["seed"]) is int and row["seed"] == pair["seed"])
        _check(type(row["common"]) is int and row["common"] == pair["common"])
        observed, baseline = pair["p95_mm"]
        limit = _value(row["limit_mm"])
        _check(limit == baseline * allowance and row["groups"].keys() == GROUPS.keys())
        outside = row["common"] - tail["common"]
        prev_n, prev_above, extra = 0, 0, 0
        prior = [observed] * 6
        for key, bands in GROUPS.items():
            g = row["groups"][key]
            _group(g, observed, limit)
            n, above = g["selected"], g["above"]
            same = [r for r in tail["p95"] if r[0] % 4 < bands]
            shared = sum(r[-1] for r in same)
            high = sum(r[-1] for r in same if r[i + 1] & 1)
            _check(extra <= n - shared <= outside and above <= high + n - shared)
            _check(0 <= above - prev_above <= n - prev_n)
            # Enlarging the eligible group can only lower the same percentile.
            current = [g["zero_mm"], g["best_pair_mm"], *g["shifts_mm"]]
            _check(all(a <= b for a, b in zip(current, prior, strict=True)))
            prior, prev_n, prev_above, extra = current, n, above, n - shared
        entire = row["groups"]["all"]
        _check(entire["selected"] == row["common"] and entire["zero_mm"] == 0)
        _check(entire["best_pair_mm"] <= baseline)
        # Linear P95 straddles two order statistics. Ties and interpolation
        # can move the first feasible edit count by one.
        below, rem = divmod(row["common"] - 1, 20)
        possible = below + bool(rem)
        count = entire["above"]
        _check(count <= possible if observed <= limit else count > below)
        for key in GROUPS:
            group = row["groups"][key]
            needed = max(0, count - below)
            if group["above"] >= needed:
                _check(group["minimum"] is not None and group["minimum"]["amount"] <= needed)
            if group["minimum"] is not None:
                _check(min(group["above"], group["minimum"]["amount"]) >= count - possible)
    return rows
