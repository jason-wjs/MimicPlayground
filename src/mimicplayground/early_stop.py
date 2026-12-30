"""Read the original BONES evaluator's nominal first-failure batches."""

import math

from .catalog import BONES
from .nominations import _failure, selection_digest, valid_digest

# That writer did not record a source split. Never reinterpret a broken
# nomination, a new-format replay or an unknown extension as an early stop.
FIELDS = frozenset(
    [
        "protocol",
        "revision",
        "states",
        "fixture_sha256",
        "ids_sha256",
        "scope",
        "init",
        "split",
        "count",
        "policy_sha256",
        "xml_sha256",
        "onnx_max_abs_error",
        "profiles",
        "mujoco",
        "ort",
        "workers",
        "batch",
        "replay_s",
    ]
)


def stopped(meta):
    return meta.get("split") == "witness" and meta.keys() == FIELDS


def _groups(meta, rows, lengths):
    # The shorter last library batch need not arrive last. Stable duration
    # ordering puts equal-length neighbors in ascending global ID order.
    ordered = sorted(lengths, key=lambda i: (-lengths[i], i))
    batch = meta["batch"]
    starts = {ordered[pos]: pos for pos in range(0, len(ordered), batch)}
    seen, ids = 0, list(rows)
    while seen < len(ids):
        pos = starts.get(ids[seen])
        if pos is None or (meta["workers"] == 1 and pos != seen):
            raise ValueError("Unexpected first motion of a stopped batch")
        group = ordered[pos : pos + batch]
        if ids[seen : seen + len(group)] != group:
            raise ValueError("Incomplete or interleaved stopped batch")
        seen += len(group)
        if any(rows[i]["nominal"]["failed"] for i in group) != (seen == len(ids)):
            raise ValueError("Expected a failure in the last completed batch only")


def verify(meta, rows):
    """Check the legacy wire format after the ordinary replay and export checks."""
    if meta["protocol"] != BONES.protocol or meta["scope"] != "subset":
        raise ValueError("Unknown witness format")
    size, workers, seconds = meta["batch"], meta["workers"], meta["replay_s"]
    parity = meta["onnx_max_abs_error"]
    if (
        any(not valid_digest(meta[k]) for k in ("states", "fixture_sha256", "xml_sha256"))
        or type(parity) not in (float, int)
        or not math.isfinite(parity)
        or parity < 0
        or type(workers) is not int
        or workers < 1
        or type(size) is not int
        or not 1 <= size <= (BONES.clips + workers - 1) // workers
        or type(seconds) not in (int, float)
        or not math.isfinite(seconds)
        or seconds <= 0
        or type(meta["count"]) is not int
        or not 0 < len(rows) == meta["count"] < BONES.clips
        or len(rows) % size not in (0, BONES.clips % size)
        or (workers == 1 and len(rows) % size)
        or meta["ids_sha256"] != selection_digest(list(rows))
    ):
        raise ValueError("Inconsistent stopped replay size, timing or arrival order")
    lengths = {}
    for i, row in rows.items():
        sample = row["nominal"]
        planned = sample["steps"] / sample["progress"]
        if not 1 <= planned <= BONES.frames:
            raise ValueError("Unexpected duration in stopped replay")
        lengths[i] = round(planned)
        _failure(sample, lengths[i])
    # Removing whole, unobserved batches preserves the grouping of all
    # completed ones. This check needs no private copy of the motion store.
    _groups(meta, rows, lengths)


def verify_library(meta, rows, lengths):
    """With the original store, also bind the batches to their exact neighbors."""
    for i, row in rows.items():
        _failure(row["nominal"], lengths[i])
    _groups(meta, rows, lengths)
