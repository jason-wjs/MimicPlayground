"""Publish a self-checking, private training snapshot without racing CPU scoring."""

import hashlib
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from .data import sha
from .train import CKPT

INDEX = "training-archive.json"
REQUIRED = {"run.json", "checkpoints.json", "environment.json", "train.log"}


def _inventory(root):
    """Only training files are immutable. Evaluation may still be running."""
    weights = root / "weights"
    if root.is_symlink() or weights.is_symlink() or not weights.is_dir():
        raise ValueError("Expected a plain run directory containing weights")
    files = {}
    for path in (*root.iterdir(), *weights.rglob("*")):
        if path.is_symlink():
            raise ValueError("Training archives do not accept symbolic links")
        if path.is_dir() or path == root / INDEX:
            continue
        if not path.is_file():
            raise ValueError("Expected a regular training file")
        key = path.relative_to(root).as_posix()
        files[key] = {"bytes": path.stat().st_size, "sha256": sha(path)}
    if not REQUIRED <= files.keys():
        raise ValueError("Missing required training files")
    info = json.loads((root / "run.json").read_text())
    saves = json.loads((root / "checkpoints.json").read_text())
    if info["status"] != "completed" or not saves:
        raise ValueError("Only completed and validated runs can be archived")
    previous = 0
    seen = set()
    for save in saves:
        name = save["file"]
        if (
            not CKPT.fullmatch(name)
            or name in seen
            or not previous < save["seconds"] <= info.get("observer_limit_s", info["budget_s"])
            or files.get(f"weights/{name}", {}).get("sha256") != save["sha256"]
        ):
            raise ValueError("Invalid timed checkpoint or checksum")
        seen.add(name)
        previous = save["seconds"]
    return {"version": 1, "files": files}


def verify(root, *, expected=None):
    """Read back every archived byte, even if the destination already exists."""
    index = root / INDEX
    if not index.is_file() or index.is_symlink():
        raise ValueError("Missing training archive index")
    manifest = json.loads(index.read_text())
    if expected is not None and manifest != expected:
        raise ValueError("Archive differs from the source run")
    if _inventory(root) != manifest:
        raise ValueError("Archive differs from its recorded checksums")
    files = manifest["files"]
    return {
        "files": len(files),
        "bytes": sum(v["bytes"] for v in files.values()),
        "manifest_sha256": sha(index),
    }


def audit(roots, *, expected=None):
    """Recheck completed training trees in place, including those written directly to durable storage."""
    digests = {}
    report = {
        "schema": "training-inventory-v1",
        "indexed_runs": 0,
        "runs_with_config": 0,
        "files": 0,
        "bytes": 0,
        "checkpoints": 0,
        "checkpoint_bytes": 0,
    }
    for root in roots:
        inventory = _inventory(root)
        files = inventory["files"]
        index = root / INDEX
        if index.exists():
            if json.loads(index.read_bytes()) != inventory:
                raise ValueError("Training archive differs from its recorded checksums")
            report["indexed_runs"] += 1
        identity = files["run.json"]["sha256"]
        if identity in digests:
            raise ValueError("Duplicate training manifest")
        encoded = json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()
        digests[identity] = hashlib.sha256(encoded).hexdigest()
        ledger = (root / "checkpoints.json").read_bytes()
        if hashlib.sha256(ledger).hexdigest() != files["checkpoints.json"]["sha256"]:
            raise ValueError("Checkpoint list changed during verification")
        report["files"] += len(files)
        report["bytes"] += sum(v["bytes"] for v in files.values())
        report["runs_with_config"] += bool({"weights/args.json", "weights/config.json"} & files.keys())
        for row in json.loads(ledger):
            report["checkpoints"] += 1
            report["checkpoint_bytes"] += files["weights/" + row["file"]]["bytes"]
    if not digests:
        raise ValueError("Expected at least one training run")
    report["runs"] = len(digests)
    report["inventory_sha256"] = hashlib.sha256("".join(sorted(digests.values())).encode()).hexdigest()
    if expected is not None and expected != report:
        raise ValueError("Training inventory differs from the previous audit")
    return report


def publish(source, destination):
    """Prepare beside the destination, then publish by a single directory rename."""
    if destination.resolve().is_relative_to(source.resolve()):
        raise ValueError("Use an archive destination outside the source run")
    manifest = _inventory(source)
    if destination.exists():
        return verify(destination, expected=manifest)
    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        ready = Path(tmp) / "run"
        ready.mkdir(mode=0o700)
        for name in manifest["files"]:
            target = ready / name
            target.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
            shutil.copyfile(source / name, target)
            with target.open("rb") as f:
                os.fsync(f.fileno())
        with (ready / INDEX).open("x") as f:
            json.dump(manifest, f, sort_keys=True, indent=2)
            f.flush()
            os.fsync(f.fileno())
        result = verify(ready, expected=manifest)
        ready.rename(destination)
    return result
