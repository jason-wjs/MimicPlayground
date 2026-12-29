"""Freeze one closed native research window for CPU replay while training continues."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

from nabla_native import timeline

from mimicplayground import boards
from mimicplayground.compare import read
from mimicplayground.data import sha
from mimicplayground.evaluate import save, selection
from mimicplayground.score import policy_for, verified_policy
from mimicplayground.sim import Policy


def select(run, clock, window):
    """Read only the prefix with durable observer records. The next stamp may be in flight."""
    raw = (run / "run.json").read_bytes()
    info = json.loads(raw)
    if (
        info["method"] != "nablamimic"
        or info["recipe"] != "native6h"
        or info.get("timing_eligible") is not False
        or info["status"] not in ("running", "completed")
    ):
        raise ValueError("Expected a running or completed native research run")
    records = read(run / "checkpoints.json")
    with (run / "weights/checkpoint_clocks.jsonl").open() as stamps:
        clocks = timeline(records, map(json.loads, islice(stamps, len(records))))
    if info["status"] == "completed":
        path = run / "native_timeline.json"
        if sha(path) != info["native_timeline_sha256"] or read(path) != clocks:
            raise ValueError("Native timeline changed")
    if clock == "updates":
        # An exact saved update is immutable as soon as both clocks are durable.
        # Never substitute an adjacent snapshot if this update was skipped.
        for record, entry in zip(records, clocks["checkpoints"], strict=True):
            if str(entry["updates"]) == window:
                return raw, record, entry
        raise ValueError("No durable checkpoint at this exact update")
    if clock not in ("observer_s", "trainer_s"):
        raise ValueError("Unknown native checkpoint clock")
    if window == "final":
        if info["status"] != "completed":
            raise ValueError("Wait for native validation before freezing the final checkpoint")
        name = clocks["final"]
    else:
        if info["status"] == "running" and clocks["checkpoints"][-1][clock] <= int(window):
            raise ValueError("Wait for a durable checkpoint beyond this window")
        name = clocks["last_at_or_before"][clock][window]
        if name is None:
            raise ValueError("No checkpoint within this window")
    i = next(i for i, item in enumerate(records) if item["file"] == name)
    return raw, records[i], clocks["checkpoints"][i]


def _files(run, name):
    folder = run / "eval" / name
    paths = {k: folder / k for k in ("policy.onnx", "policy.check.npz", "export.json")}
    for filename in ("jax-parity.json", "jax-replay-parity.json"):
        if (folder / filename).is_file():
            paths[filename] = folder / filename
    return paths | {name: run / "weights" / name}


def verify(run, out):
    """Check the same cutoff and exact export against a live or archived native run."""
    window = read(out / "window.json")
    raw, record, entry = select(run, window["clock"], window["window"])
    info = json.loads(raw)
    source = read(out / "source-run.json")
    fixed = ("seed", "started_utc", "commit", "states", "fixture_sha256", "nabla_train_sha256")
    if (
        window["timing_eligible"] is not False
        or window["checkpoint"] != entry
        or window["source_run_sha256"] != sha(out / "source-run.json")
        or any(source[k] != info[k] for k in fixed)
    ):
        raise ValueError("Frozen checkpoint or run identity changed")
    verified_policy(out, record, info)
    files = _files(run, record["file"])
    for key in ("policy.onnx", "policy.check.npz", "export.json", record["file"]):
        if key not in window["files"]:
            raise ValueError("Incomplete frozen export")
    for key, digest in window["files"].items():
        if key not in files or sha(files[key]) != digest or sha(out / key) != digest:
            raise ValueError(f"Changed native export file {key}")
    if window["files"][record["file"]] != record["sha256"]:
        raise ValueError("Native actor digest changed")
    return entry


def freeze(run, out, python, clock, window):
    raw, record, entry = select(run, clock, window)
    if out.exists():
        raise FileExistsError(out)
    args = SimpleNamespace(run=run, python=python)
    policy = policy_for(args, json.loads(raw), record)
    parity = Policy(policy).parity
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "snapshot"
        stage.mkdir(mode=0o700)
        digests = {}
        for key, path in _files(run, record["file"]).items():
            shutil.copyfile(path, stage / key)
            digests[key] = sha(stage / key)
        (stage / "source-run.json").write_bytes(raw)
        save(
            stage / "window.json",
            {
                "timing_eligible": False,
                "clock": clock,
                "window": window,
                "checkpoint": entry,
                "source_run_sha256": sha(stage / "source-run.json"),
                "onnx_max_abs_error": parity,
                "files": digests,
            },
        )
        verify(run, stage)
        stage.rename(out)
    return entry


def attach_dev(run, out, store):
    """Attach a complete, verified dev replay without modifying the source window."""
    info = read(run / "run.json")
    if info["status"] != "completed":
        raise ValueError("Only a completed native run can receive a dev replay")
    entry = verify(run, out)
    record = {"file": entry["file"], "seconds": entry["observer_s"], "sha256": entry["sha256"]}
    destination = run / "eval" / entry["file"] / "dev"
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    identity, bounds = selection(store, "dev", False)
    files = [out / "dev" / name for name in ("clips.jsonl", "summary.json")]
    hashes = {p: sha(p) for p in files}
    summary = boards.evidence(out, "dev", record, info, expected_ids={b[0] for b in bounds})
    if any(summary.get(k) != value for k, value in identity.items()) or (
        "check_sha256" in summary and summary["check_sha256"] != sha(out / "policy.check.npz")
    ):
        raise ValueError("Wrong development selection or parity fixture")
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "dev"
        stage.mkdir(mode=0o700)
        for source, digest in hashes.items():
            copied = stage / source.name
            shutil.copyfile(source, copied)
            if sha(copied) != digest:
                raise ValueError("Development replay changed during attachment")
        # Same filesystem. GNU mv -nT also refuses an empty destination that
        # appeared during validation, which a plain directory rename can replace.
        moved = subprocess.run(["mv", "-nT", "--", stage, destination], check=False)
        if stage.exists() and os.path.lexists(destination):
            raise FileExistsError(destination)
        moved.check_returncode()
        if stage.exists():
            raise RuntimeError("Failed to publish the development replay")
    return entry


def main():
    os.umask(0o077)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--python", type=Path, help="PyTorch export interpreter")
    parser.add_argument("--clock", choices=("observer_s", "trainer_s"), default="observer_s")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--window", choices=("1800", "10800", "21600", "final"))
    target.add_argument("--update", type=int, help="Exact durable update for a matched research comparison")
    parser.add_argument("--store", type=Path, help="BONES store for checking the exact dev selection")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--verify", action="store_true")
    action.add_argument("--attach-dev", action="store_true")
    args = parser.parse_args()
    if args.attach_dev:
        if args.store is None:
            parser.error("--attach-dev requires --store")
        result = attach_dev(args.run, args.out, args.store)
    elif args.verify:
        result = verify(args.run, args.out)
    elif args.python and args.update is not None:
        result = freeze(args.run, args.out, args.python, "updates", str(args.update))
    elif args.python and args.window:
        result = freeze(args.run, args.out, args.python, args.clock, args.window)
    else:
        parser.error("Provide --python and either --window or --update when creating a new snapshot")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
