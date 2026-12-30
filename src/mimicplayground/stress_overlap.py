"""Match fixed delay and randomized failures on each motion without publishing IDs."""

import numpy as np

from .method_pairs import BINS, failure_pattern
from .sim import PROFILES


def collect(groups, failed):
    """One three-seed failure mask per condition. Retain only nonempty cells."""
    result = {}
    for method, names in groups.items():
        masks = tuple(failure_pattern(names, p, failed) for p in PROFILES)
        cells = np.ravel_multi_index(masks, (BINS,) * len(PROFILES))
        counts = np.bincount(cells, minlength=BINS ** len(PROFILES)).reshape((BINS,) * len(PROFILES))
        result[method] = [[*index, int(counts[tuple(index)])] for index in np.argwhere(counts).tolist()]
    return result


def check(data, n):
    studies, tables = data["repeatability"], data["stress_overlap"]
    if not isinstance(tables, dict) or tables.keys() != studies.keys():
        raise ValueError("Expected one stress table per complete seed group")
    excluded = 0
    for method, study in studies.items():
        rows = tables[method]
        if not isinstance(rows, list) or not 1 <= len(rows) <= BINS**3:
            raise ValueError("Invalid stress table length")
        hist = [[0] * BINS for _ in PROFILES]
        previous = None
        common = 0
        for row in rows:
            if (
                not isinstance(row, list)
                or len(row) != 4
                or any(type(x) is not int for x in row)
                or any(not 0 <= x < BINS for x in row[:3])
                or not 1 <= row[3] <= n
                or previous is not None
                and previous >= row[:3]
            ):
                raise ValueError("Invalid, duplicate or unordered stress outcomes")
            previous = row[:3]
            for buckets, mask in zip(hist, previous, strict=True):
                buckets[mask] += row[3]
            if not any(previous):
                common = row[3]
        excluded += n - common
        if common < data["common"] or any(
            study["profiles"][p]["failure_patterns"] != counts
            for p, counts in zip(PROFILES, hist, strict=True)
        ):
            raise ValueError("Joint stress outcomes contradict the three-seed results")
        for i, run in enumerate(study["runs"]):
            bit = 1 << i
            for j, p in enumerate(PROFILES[1:], 1):
                lost = sum(r[3] for r in rows if r[j] & bit and not r[0] & bit)
                recovered = sum(r[3] for r in rows if r[0] & bit and not r[j] & bit)
                trial = data["runs"][run][p]
                if (lost, recovered) != (trial["lost"], trial["recovered"]):
                    raise ValueError("Joint stress outcomes contradict per-seed losses or recoveries")
    if len(studies) * 3 == len(data["runs"]) and n - data["common"] > excluded:
        raise ValueError("Too few shared successes for these stress outcomes")
