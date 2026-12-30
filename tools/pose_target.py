"""Sensitivity of the paired nominal P95 to a change in one starting-height group."""

import math

import numpy as np

from mimicplayground import recipe_strata
from mimicplayground.compare import RULES


def first_passing(maximum, value, limit):
    """Both perturbations monotonically lower a fixed population's percentile."""
    if value(maximum) > limit:
        return None
    lo, hi = -1, maximum
    while hi - lo > 1:
        k = (hi + lo) // 2
        if value(k) <= limit:
            hi = k
        else:
            lo = k
    return {"amount": int(hi), "p95_mm": value(hi), "previous_mm": value(hi - 1) if hi else None}


def group(x, baseline, selected, limit):
    def percentile(v):
        return float(np.percentile(v, 95))

    def shifted(mm):
        return percentile(np.where(selected, np.maximum(0, x - mm), x))

    # With k edits, zeroing the k largest selected errors minimizes every
    # order statistic. Sorting within the selected set keeps ties harmless.
    positions = np.flatnonzero(selected)
    ranked = positions[np.argsort(-x[positions])]

    def reduced(k):
        v = x.copy()
        v[ranked[:k]] = 0
        return percentile(v)

    n = len(ranked)
    maximum = math.ceil(10 * float(x[ranked[0]])) if n else 0
    return {
        "selected": n,
        "above": int(np.count_nonzero(selected & (x > limit))),
        "best_pair_mm": percentile(np.where(selected, np.minimum(x, baseline), x)),
        "shifts_mm": [shifted(m) for m in (1, 2, 5, 10)],
        "zero_mm": reduced(n),
        "minimum": first_passing(n, reduced, limit),
        "uniform": first_passing(maximum, lambda k: shifted(k / 10), limit),
    }


def measure(failed, values, groups):
    """Use each seed pair's eligible motions after pose_tail.measure has checked them."""
    rows = []
    allowed = RULES["max_relative_increase"]["p95_mpjpe_mm"]
    for seed, flags, metrics in zip(RULES["formal_seeds"], failed, values, strict=True):
        keep = ~flags.any(axis=0)
        x, baseline = metrics[:, keep]
        limit = float(np.percentile(baseline, 95)) * (1 + allowed)
        height = groups[keep] % len(recipe_strata.HEIGHT)
        rows.append(
            {
                "seed": seed,
                "common": int(keep.sum()),
                "limit_mm": limit,
                "groups": {
                    key: group(x, baseline, height < n, limit)
                    for key, n in (("below55", 1), ("below75", 2), ("all", len(recipe_strata.HEIGHT)))
                },
            }
        )
    return rows
