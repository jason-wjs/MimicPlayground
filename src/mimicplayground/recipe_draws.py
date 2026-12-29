"""Matched follow-up of cross-seed regressions under fresh dynamics draws."""

from collections import Counter

import numpy as np

from .recipe_strata import assign

SCHEMA = "g1-recipe-draws-v1"
ORDER = "YNU"


def outcome(errors):
    """Rows alternate official and Budget30 for each seed. NaN is a failed rollout."""
    if errors.ndim != 2 or errors.shape[0] != 6 or np.isinf(errors).any() or (errors < 0).any():
        raise ValueError("Expected six nonnegative MPJPE measurements or failure markers")
    positive = (errors[1::2] - errors[::2] >= 5).all(axis=0)
    return np.select([np.isnan(errors).any(axis=0), positive], ["U", "Y"], default="N")


def match(steps, z, errors):
    """Greedy matching without replacement in ascending BONES motion order."""
    strata = assign(steps, z)
    codes = outcome(errors)
    if codes.shape != steps.shape or not (codes == "Y").any():
        raise ValueError("Missing or unaligned cases")
    available = codes == "N"
    heights = z.astype(float)
    pairs = []
    for i in np.flatnonzero(codes == "Y"):
        candidates = np.flatnonzero(available & (strata == strata[i]))
        if not candidates.size:
            raise ValueError("No remaining control in the same stratum")
        gaps = abs(steps[candidates] - steps[i])
        nearest = candidates[gaps == gaps.min()]
        j = nearest[np.argmin(abs(heights[nearest] - heights[i]))]
        pairs.append((i, j))
        available[j] = False
    return np.asarray(pairs)


def balance(pairs, steps, z):
    def gaps(vector):
        left, right = vector[pairs].T
        diff = np.abs(left - right)
        return dict(zip(("median", "p95", "max"), np.percentile(diff, [50, 95, 100]).tolist(), strict=True))

    return {"pairs": len(pairs), "steps": gaps(steps), "height_mm": gaps(z.astype(float) * 1000)}


def _classify(draws):
    yes, no = [(draws == k).sum(axis=0) >= 2 for k in "YN"]
    return np.select([yes, no], ["Y", "N"], default="U")


def _counts(codes):
    return {k: int(np.count_nonzero(codes == k)) for k in ORDER}


def difference_bounds(paired, remove):
    """Extremes of the matched rate difference after deleting any number of whole pairs."""
    table = np.asarray(paired)
    if table.shape != (3, 3) or table.dtype.kind not in "iu" or np.any(table < 0):
        raise ValueError("Expected a nonnegative 3 by 3 matched table")
    n = int(table.sum())
    if type(remove) is not int or not 0 <= remove < n:
        raise ValueError("At least one pair must remain")
    keep = n - remove

    def lowest(t):
        # Force undecided rows negative and undecided columns positive.
        # Keep every possible -1, then any zeros, then the unavoidable +1s.
        losses = int(t[1:, [0, 2]].sum())
        gains = int(t[0, 1])
        return (max(gains - remove, 0) - min(losses, keep)) / keep

    return [lowest(table), -lowest(table.T)]


def _group(draws, final):
    return {
        "certain": int(np.count_nonzero(final == "Y")),
        "possible": int(np.count_nonzero(final != "N")),
        "complete": int(np.count_nonzero((draws != "U").all(axis=0))),
        "per_draw": [_counts(row) for row in draws],
        "patterns": dict(sorted(Counter(map("".join, draws.T)).items())),
    }


def frequencies(draws):
    """Columns alternate case and control. Exclude the original draw from the endpoint."""
    if (
        draws.ndim != 2
        or draws.shape[0] != 3
        or not draws.size
        or draws.shape[1] % 2
        or not np.isin(draws, list(ORDER)).all()
    ):
        raise ValueError("Expected matched outcomes from three fresh draws")
    cases, controls = draws[:, ::2], draws[:, 1::2]
    left, right = _classify(cases), _classify(controls)
    return {
        "cases": _group(cases, left),
        "controls": _group(controls, right),
        "paired": [[int(np.count_nonzero((left == i) & (right == j))) for j in ORDER] for i in ORDER],
    }


def repeat_check(original, repeated):
    """Quantify any batch-dependent discrepancies for the original RNG stream."""
    if (
        original.shape != repeated.shape
        or original.shape[1] % 2
        or not original.size
        or not (outcome(original).reshape(-1, 2) == ["Y", "N"]).all()
    ):
        raise ValueError("Expected the original ordered case and control measurements")
    codes = outcome(repeated)
    differences = abs(original - repeated)
    finite = differences[np.isfinite(differences)]
    return {
        "classifications": [list(_counts(codes[i::2]).values()) for i in range(2)],
        "failures": np.isnan(repeated).sum(axis=1).tolist(),
        "exact": int(np.count_nonzero(finite == 0)),
        "max_abs_mm": float(finite.max()) if finite.size else None,
        "p95_abs_mm": float(np.percentile(finite, 95)) if finite.size else None,
    }
