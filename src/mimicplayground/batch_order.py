"""Preserve the original duration-sorted batches during a nominal subset check."""

from .evaluate import SIZES


def valid_size(size):
    # Width one is reserved for single-threaded latency measurements.
    return type(size) is int and 2 <= size <= SIZES["screen"]


def expand(targets, ordered, size):
    """Add all neighbors, including those in the shorter final group."""
    if (
        not valid_size(size)
        or not isinstance(targets, list)
        or not 0 < len(targets) <= SIZES["screen"]
        or any(type(i) is not int or not 0 <= i < len(ordered) for i in targets)
        or sorted(set(targets)) != targets
    ):
        raise ValueError("Invalid library batch selection")
    wanted = set(targets)
    starts = {i // size * size for i, row in enumerate(ordered) if row[0] in wanted}
    ids = sorted(row[0] for start in starts for row in ordered[start : start + size])
    if len(ids) > SIZES["screen"]:
        raise ValueError("Expanded library batches exceed the witness limit. Select fewer targets.")
    if not wanted.issubset(ids):
        raise ValueError("Inconsistent library batch IDs")
    return ids, len(starts)


def groups(rows, size, lengths, *, prefix=False):
    """Verify complete batches in arrival order. Equal lengths use ascending ID."""
    ordered = sorted(lengths, key=lambda i: (-lengths[i], i))
    starts = {ordered[pos]: pos for pos in range(0, len(ordered), size)}
    seen, ids = 0, list(rows)
    while seen < len(ids):
        pos = starts.get(ids[seen])
        if pos is None or (prefix and pos != seen):
            raise ValueError("Unexpected first motion in a replay batch")
        group = ordered[pos : pos + size]
        if ids[seen : seen + len(group)] != group:
            raise ValueError("Incomplete or interleaved replay batch")
        seen += len(group)
        yield group, seen == len(ids)


def verify(meta, rows, lengths):
    """Check the batch boundaries of a neighbor-expanded witness against the store."""
    size = meta["library_batch"]
    if not valid_size(size) or type(meta.get("batch")) is not int or meta["batch"] != min(size, len(rows)):
        raise ValueError("Different library batch size")
    for _ in groups(rows, size, lengths):
        pass
