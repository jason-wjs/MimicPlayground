"""Verify a completed replay against a second copy's interrupted full-library journal."""

import fcntl
import hashlib
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from .boards import checkpoint_ledger, replay_evidence
from .compare import read
from .data import sha
from .evaluate import save, selection
from .nominations import _failure
from .replay_progress import read_part
from .score import STAGES, verified_digest

# Older complete replays predate these journal fields. Never fill them in by inference.
LEGACY = {"implementation", "numpy", "check_sha256"}
FILES = ("summary.json", "clips.jsonl")


def _copies(source, target, filename):
    info = read(source / "run.json")
    ledger = checkpoint_ledger(source, info["budget_s"])
    if (
        info["status"] != "completed"
        or read(target / "run.json") != info
        or read(target / "checkpoints.json") != ledger
    ):
        raise ValueError("Expected two copies of the same completed training run")
    ck = next((row for row in ledger if row["file"] == filename), None)
    if not ck:
        raise ValueError("Checkpoint absent from the timed ledger")
    a, b = (r / "eval" / filename for r in (source, target))
    if a.samefile(b) or read(a / "export.json") != read(b / "export.json"):
        raise ValueError("Expected separate directories with the same export")
    for root in (source, target):
        if sha(root / "weights" / filename) != ck["sha256"]:
            raise ValueError("Weight differs from the timed checkpoint")
    verified_digest(b, ck, info)
    return info, ck, a, b


def _match_inputs(data, summary, identity, xml, policy, stage, count, allow_legacy):
    inputs, size = data["inputs"], data["size"]
    profiles = STAGES[stage][1]
    expected = {
        **identity,
        "xml_sha256": sha(xml),
        "policy_sha256": policy["policy_sha256"],
        "check_sha256": policy["check_sha256"],
        "profiles": list(profiles),
        "clips": count,
    }
    if (
        type(size) is not int
        or size < 1
        or size != summary["batch"]
        or type(inputs.get("batch")) is not int
        or size > inputs["batch"]
        or "latency" in summary
        or "reused_profiles" in summary
        or "reused_profiles" in inputs
        or any(inputs.get(k) != v for k, v in expected.items())
        or not {"mujoco", "ort", "numpy", "implementation", "batch", "onnx_max_abs_error"} <= inputs.keys()
    ):
        raise ValueError("Expected matching fresh full-library batches and evaluation inputs")
    missing = LEGACY - summary.keys()
    if missing and not allow_legacy:
        raise ValueError("Missing runtime provenance in legacy evidence. Inspect the original report first.")
    for key, value in inputs.items():
        if key not in missing | {"profiles", "clips", "batch"} and summary.get(key) != value:
            raise ValueError(f"Replay and journal disagree on {key}")
    return size, sorted(missing)


def _overlap(journal, manifest, size, ordered, rows):
    token = hashlib.sha256(manifest).digest()
    snapshot = hashlib.sha256(token)
    count = 0
    files = sorted(journal.glob("*.part"))
    for file in files:
        if len(file.stem) != 8 or not file.stem.isascii() or not file.stem.isdigit():
            raise ValueError("Unexpected replay part name")
        index, group, tag = read_part(file, token)
        expected = ordered[index * size : (index + 1) * size]
        if not expected or len(group) != len(expected):
            raise ValueError("Unexpected replay part size or index")
        for actual, (i, *_) in zip(group, expected, strict=True):
            if type(actual.get("id")) is not int or actual != {"id": i, **rows[i]}:
                raise ValueError("Sealed measurements differ from the complete replay")
        count += len(group)
        snapshot.update(tag)
    if (
        not count
        or (journal / "inputs.json").read_bytes() != manifest
        or sorted(journal.glob("*.part")) != files
    ):
        raise ValueError("Expected a stable journal with at least one sealed batch")
    return count, snapshot.hexdigest()


def _publish(src, dst, audit):
    # Copy the original proof, never combine partial rows or upgrade the recorded runtime.
    with TemporaryDirectory(dir=dst.parent) as tmp:
        ready = Path(tmp) / "result"
        ready.mkdir(mode=0o700)
        for name in FILES:
            shutil.copyfile(src / name, ready / name)
            if sha(ready / name) != audit["sha256"][name]:
                raise ValueError("Source changed during recovery")
        save(ready / "recovery.json", audit)
        if os.path.lexists(dst):
            raise FileExistsError(dst)
        ready.rename(dst)


def recover(source, target, filename, stage, store, xml, *, publish=False, allow_legacy=False):
    """Require a matching timed save, full coverage and agreement on every sealed clip."""
    if stage not in ("nominal", "final"):
        raise ValueError("Only full nominal and final replays can be recovered")
    info, ck, a, b = _copies(source, target, filename)
    src, dst = a / stage, b / stage
    journal = b / f".{stage}.partial"
    fd = os.open(journal, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if os.path.lexists(dst):
            raise FileExistsError(dst)
        manifest = (journal / "inputs.json").read_bytes()
        identity, bounds = selection(store, "full", False)
        digests = {name: sha(src / name) for name in FILES}
        size, missing = _match_inputs(
            json.loads(manifest),
            read(src / "summary.json"),
            identity,
            xml,
            read(b / "export.json"),
            stage,
            len(bounds),
            allow_legacy,
        )
        _, rows = replay_evidence(a, stage, ck, info)
        for i, start, end, _ in bounds:
            for metrics in rows[i].values():
                _failure(metrics, end - start - 1)
        bounds.sort(key=lambda x: x[1] - x[2])
        compared, snapshot = _overlap(journal, manifest, size, bounds, rows)
        if any(sha(src / name) != digest for name, digest in digests.items()):
            raise ValueError("Source changed during verification")
        audit = {
            "schema": "mplay-recovery-v1",
            "stage": stage,
            "count": len(rows),
            "compared_clips": compared,
            "journal_sha256": snapshot,
            "sha256": digests,
            "missing_fields": missing,
            "published": publish,
        }
        if publish:
            _publish(src, dst, audit)
        return audit
    finally:
        os.close(fd)


def runtime(policy):
    """Mirror the frozen v1 evaluator identity without changing its implementation digest."""
    import mujoco
    import numpy
    import onnxruntime

    from .sim import Policy

    return {
        "mujoco": mujoco.__version__,
        "ort": onnxruntime.__version__,
        "numpy": numpy.__version__,
        "onnx_max_abs_error": Policy(policy).parity,
        "implementation": {
            name: sha(Path(__file__).with_name(name))
            for name in ("g1.py", "sim.py", "evaluate.py", "shards.py", "nabla.py")
        },
    }


def reuse_complete(source, target, filename, stage, prepared, xml, size):
    """Adopt an intact copy, or supply a verified nominal input for the two stress conditions."""
    info, ck, a, b = _copies(source, target, filename)
    identity, bounds = prepared
    if not os.path.lexists(a / stage) and stage == "final":
        stage = "nominal"
    elif os.path.lexists(b / f".{stage}.partial"):
        raise ValueError("Target has a partial replay. Resume it or use recover-replay.")
    src = a / stage
    digests = {name: sha(src / name) for name in FILES}
    summary = read(src / "summary.json")
    if summary.get("batch") != size or "latency" in summary:
        raise ValueError("Expected the same effective batch and a non-latency replay")
    expected = {
        **identity,
        **runtime(b / "policy.onnx"),
        "xml_sha256": sha(xml),
        "check_sha256": sha(b / "policy.check.npz"),
    }
    if any(summary.get(k) != v for k, v in expected.items()):
        raise ValueError("Different replay inputs or runtime provenance")
    _, rows = replay_evidence(a, stage, ck, info, expected_ids={i for i, *_ in bounds})
    for i, start, end, _ in bounds:
        for metrics in rows[i].values():
            _failure(metrics, end - start - 1)
    if any(sha(src / name) != digest for name, digest in digests.items()):
        raise ValueError("Source changed during verification")
    return src, {"schema": "mplay-complete-reuse-v1", "stage": stage, "sha256": digests, "count": len(rows)}
