"""Run a CPU-only G1 check on an already published research checkpoint."""

import argparse
import json
import os
import tempfile
from pathlib import Path

from .compare import read, replay
from .data import sha
from .evaluate import evaluate, save, selection
from .research import PROTOCOL
from .score import policy_for
from .sim import PROFILES, Policy


def checked_run(args):
    info = read(args.run / "run.json")
    if (
        info["protocol"] != PROTOCOL
        or info["status"] not in ("running", "completed")
        or info["method"] != "xmimic"
        or info["scope"] != "bones129k"
    ):
        raise ValueError("Expected a running or completed BONES XMimic research run")
    return info


def export_all(args):
    """Retain verified FP32 actors for every recorded save, without replaying any motions."""
    info = checked_run(args)
    if info["status"] != "completed":
        raise ValueError("Complete the run before exporting all checkpoints")
    records = read(args.run / "checkpoints.json")
    interval = read(args.run / "weights/args.json")["ckpt_every"]
    stop = info["iterations"]
    if (
        interval <= 0
        or stop <= 0
        or stop % interval
        or [r["file"] for r in records] != [f"ckpt_{i:06d}.npz" for i in range(interval, stop + 1, interval)]
    ):
        raise ValueError("Incomplete checkpoint sequence")
    exports = []
    for record in records:
        policy = policy_for(args, info, record)
        exports.append({**read(policy.parent / "export.json"), "onnx_max_abs_error": Policy(policy).parity})
    save(args.run / "research-exports.json", exports)
    return exports


def probe(args):
    info = checked_run(args)
    if not 0 < args.update <= info["iterations"]:
        raise ValueError("Checkpoint outside the training horizon")
    records = [r for r in read(args.run / "checkpoints.json") if r["file"] == f"ckpt_{args.update:06d}.npz"]
    if len(records) != 1:
        raise ValueError("The requested checkpoint has not been published exactly once")
    identity, clips = selection(args.store, "quick", False)
    if len(clips) != 32 or any(info[k] != identity[k] for k in ("revision", "states", "fixture_sha256")):
        raise ValueError("Probe store or fixture differs from the training run")
    policy = policy_for(args, info, records[0])
    dest = policy.parent / "probe32"
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=policy.parent) as tmp:
            pending = Path(tmp) / "pending"
            evaluate(
                policy,
                args.xml,
                pending,
                args.store,
                workers=1,
                split="quick",
                profiles=PROFILES,
                batch=32,
                prepared=(identity, clips),
            )
            pending.rename(dest)
    result, rows = replay(dest)
    if (
        set(rows) != {c[0] for c in clips}
        or set(result["profiles"]) != set(PROFILES)
        or any(result.get(k) != v for k, v in identity.items())
        or sha(policy) != result["policy_sha256"]
        or sha(args.xml) != result["xml_sha256"]
    ):
        raise ValueError("Cached probe differs from the requested replay")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--python", type=Path, required=True, help="MimicNow export interpreter")
    p.add_argument("--store", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--update", type=int)
    mode.add_argument("--export-all", action="store_true", help="Verify every actor without running physics")
    p.add_argument("--xml", type=Path, default=Path("external/MimicNow/data/g1_description/g1_29dof.xml"))
    p.set_defaults(party=None)
    args = p.parse_args()
    if not args.export_all and args.store is None:
        p.error("--update requires --store")
    os.environ.update(
        CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
    )
    result = export_all(args) if args.export_all else probe(args)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
