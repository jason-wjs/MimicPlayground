"""Describe consistent 5 mm changes by reference duration and initial pelvis height."""

import numpy as np

from .evaluate import selection

DURATION = ("under5", "5to10", "10to20", "20plus")
HEIGHT = ("low", "middle", "reference", "above")


def assign(steps, z):
    """Duration is in 50 Hz intervals. Keep the height boundaries from the paired start study."""
    if steps.shape != z.shape or steps.ndim != 1 or not np.isfinite(z).all() or not (steps > 0).all():
        raise ValueError("Invalid start or motion length")
    duration = np.searchsorted([250, 500, 1000], steps, side="right")
    height = np.select([z < 0.55, z < 0.75, z <= 0.85], [0, 1, 2], default=3)
    return duration * len(HEIGHT) + height


def references(store, manifest):
    """Use the same ordered input arrays as all six CPU replays."""
    info, bounds = selection(store, "full", False)
    if (
        any(
            info[k] != manifest[k]
            for k in ("protocol", "scope", "revision", "states", "fixture_sha256", "init")
        )
        or len(bounds) != manifest["clips"]
        or any(i != row[0] for i, row in enumerate(bounds))
    ):
        raise ValueError("Motion groups require the same full store as the ranked policies")
    states = np.load(store / "states.npy", mmap_mode="r", allow_pickle=False)
    z = states[[b[1] for b in bounds], 2]
    steps = np.asarray([end - start - 1 for _, start, end, _ in bounds])
    return bounds, steps, z


def groups(store, manifest):
    _, steps, z = references(store, manifest)
    return assign(steps, z)


def summarize(indices, common, largest, smallest):
    """Exclude interrupted clips from both directions, even if the partial error is large."""
    mask = (None, common, common & (largest <= -5), common & (smallest >= 5))
    counts = [
        np.bincount(indices if m is None else indices[m], minlength=len(DURATION) * len(HEIGHT)) for m in mask
    ]
    cells = iter(np.stack(counts, axis=1).tolist())
    return {d: {h: next(cells) for h in HEIGHT} for d in DURATION}


def verify(table, count, shared, changes):
    """Validate both denominators and both directions against the unstratified report."""
    if not isinstance(table, dict) or set(table) != set(DURATION):
        raise ValueError("Invalid duration groups")
    rows = []
    for d in DURATION:
        cells = table[d]
        if not isinstance(cells, dict) or set(cells) != set(HEIGHT):
            raise ValueError("Invalid height groups")
        for h in HEIGHT:
            cell = cells[h]
            if (
                not isinstance(cell, list)
                or len(cell) != 4
                or any(type(x) is not int or x < 0 for x in cell)
                or not cell[2] + cell[3] <= cell[1] <= cell[0]
            ):
                raise ValueError("Invalid group size or direction counts")
            rows.append(cell)
    if list(map(sum, zip(*rows, strict=True))) != [count, shared, *changes]:
        raise ValueError("Motion groups disagree with six-policy outcomes")
    return tuple(row[0] for row in rows)


def margins(table):
    """Preserve both denominators when collapsing a verified cross-tabulation."""
    matrix = np.asarray([[table[d][h] for h in HEIGHT] for d in DURATION])
    return {"duration": matrix.sum(axis=1).tolist(), "height": matrix.sum(axis=0).tolist()}
