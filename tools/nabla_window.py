"""Freeze one closed native research window for CPU replay while training continues."""

import argparse
import json
import os
import shutil
import tempfile
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

from nabla_native import timeline

from mimicplayground.compare import read
from mimicplayground.data import sha
from mimicplayground.evaluate import save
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


def main():
    os.umask(0o077)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--python", type=Path, help="PyTorch export interpreter")
    parser.add_argument("--clock", choices=("observer_s", "trainer_s"), default="observer_s")
    parser.add_argument("--window", choices=("1800", "10800", "21600", "final"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        result = verify(args.run, args.out)
    elif args.python and args.window:
        result = freeze(args.run, args.out, args.python, args.clock, args.window)
    else:
        parser.error("Provide --python and --window when creating a new snapshot")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
