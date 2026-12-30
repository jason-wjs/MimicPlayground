"""Read legacy BONES first-failure batches and versioned nominal prefixes."""

import hashlib
import math

from .batch_order import groups
from .catalog import BONES, FULL, for_evidence
from .nominations import _failure, selection_digest, valid_digest
from .shards import _json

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


PREFIX = "first-failure"
RULE = "nominal-prefix-v1"
SOURCES = {"g1.py", "sim.py", "evaluate.py", "shards.py", "nabla.py"}
EXTRA = {"full_ids_sha256", "stop_rule", "requested_batch", "journal_sha256"}


def stopped(meta):
    if meta.get("split") == PREFIX:
        fields = FIELDS | EXTRA | {"check_sha256", "implementation", "numpy"}
        if meta.get("protocol") == FULL.protocol:
            fields |= {"index_sha256", "names_sha256"}
        return meta.keys() == fields and meta["stop_rule"] == RULE
    return meta.get("split") == "witness" and meta.keys() == FIELDS


def _journal_digest(meta, spec):
    """Reconstruct the exact input manifest, including effective and requested width."""
    inputs = {k: v for k, v in meta.items() if k not in EXTRA | {"count", "workers", "replay_s"}}
    inputs.update(
        batch=meta["requested_batch"],
        ids_sha256=meta["full_ids_sha256"],
        profiles=["nominal"],
        scope=spec.scope,
        clips=spec.clips,
        split="full",
    )
    return hashlib.sha256(_json({"inputs": inputs, "size": meta["batch"]})).hexdigest()


def _groups(meta, rows, lengths):
    prefix = meta["split"] == PREFIX or meta["workers"] == 1
    for group, last in groups(rows, meta["batch"], lengths, prefix=prefix):
        if any(rows[i]["nominal"]["failed"] for i in group) != last:
            raise ValueError("Expected a failure in the last completed batch only")


def verify(meta, rows):
    """Validate source identity and grouping after ordinary replay and export checks."""
    if not stopped(meta) or meta["scope"] != "subset":
        raise ValueError("Unknown witness format")
    spec = for_evidence(meta["scope"], meta["protocol"])
    prefix = meta["split"] == PREFIX
    if prefix:
        sources = meta["implementation"]
        if (
            meta["full_ids_sha256"] != selection_digest(range(spec.clips))
            or type(meta["requested_batch"]) is not int
            or type(meta["batch"]) is not int
            or not 1 <= meta["batch"] <= meta["requested_batch"]
            or meta["journal_sha256"] != _journal_digest(meta, spec)
            or set(meta["profiles"]) != {"nominal"}
            or not valid_digest(meta["check_sha256"])
            or not isinstance(sources, dict)
            or sources.keys() != SOURCES
            or not all(valid_digest(h) for h in sources.values())
            or not isinstance(meta["numpy"], str)
            or not meta["numpy"]
        ):
            raise ValueError("Inconsistent first-failure provenance")
    elif spec != BONES:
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
        or not 1 <= size <= (spec.clips if prefix else (spec.clips + workers - 1) // workers)
        or type(seconds) not in (int, float)
        or not math.isfinite(seconds)
        or seconds <= 0
        or type(meta["count"]) is not int
        or not 0 < len(rows) == meta["count"] < spec.clips
        or len(rows) % size not in (0, spec.clips % size)
        or ((prefix or workers == 1) and len(rows) % size)
        or meta["ids_sha256"] != selection_digest(list(rows))
    ):
        raise ValueError("Inconsistent stopped replay size, timing or arrival order")
    lengths = {}
    for i, row in rows.items():
        sample = row["nominal"]
        planned = sample["steps"] / sample["progress"]
        if not 1 <= planned <= spec.frames:
            raise ValueError("Unexpected duration in stopped replay")
        lengths[i] = round(planned)
        _failure(sample, lengths[i])
    # Removing whole, unobserved batches preserves the grouping of all
    # completed ones. This check needs no private copy of the motion store.
    _groups(meta, rows, lengths)


def verify_library(meta, rows, lengths):
    """With the original store, also bind the batches to their exact neighbors."""
    if meta["split"] == PREFIX:
        spec = for_evidence(meta["scope"], meta["protocol"])
        if len(lengths) != spec.clips or any(i not in lengths for i in range(spec.clips)):
            raise ValueError("Incomplete first-failure library")
    for i, row in rows.items():
        _failure(row["nominal"], lengths[i])
    _groups(meta, rows, lengths)
