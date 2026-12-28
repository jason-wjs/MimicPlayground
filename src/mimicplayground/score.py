"""Export each timed checkpoint once. Publish only completed replay directories."""

import subprocess
import sys
import tempfile
from pathlib import Path

from .compare import read
from .data import sha
from .evaluate import evaluate, save, selection
from .sim import PROFILES

STAGES = {
    "quick": ("quick", ("nominal",)),
    "dev": ("dev", PROFILES),
    "screen": ("screen", ("nominal",)),
    "nominal": ("full", ("nominal",)),
    "final": ("full", PROFILES),
    "latency": ("quick", ("nominal",)),
}


def policy_for(args, info, record):
    source = args.run / "weights" / record["file"]
    folder = args.run / "eval" / source.name
    if sha(source) != record["sha256"]:
        raise ValueError("Checkpoint digest changed")
    if not folder.exists():
        folder.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            pending = Path(tmp) / "export"
            policy = pending / "policy.onnx"
            cmd = [str(args.python.absolute()), "tools/export.py", info["method"], str(source), str(policy)]
            if args.party:
                cmd.extend(["--party", str(args.party)])
            subprocess.run(cmd, check=True, stdout=sys.stderr)
            save(
                pending / "export.json",
                {
                    **record,
                    "policy_sha256": sha(policy),
                    "check_sha256": sha(policy.with_suffix(".check.npz")),
                },
            )
            pending.rename(folder)
    return verified_policy(folder, record)


def verified_policy(folder, record):
    manifest = read(folder / "export.json")
    path = folder / "policy.onnx"
    if (
        any(manifest[k] != record[k] for k in ("seconds", "sha256", "file"))
        or sha(path) != manifest["policy_sha256"]
        or sha(path.with_suffix(".check.npz")) != manifest["check_sha256"]
    ):
        raise ValueError("Export differs from the timed checkpoint record")
    return path


def score_run(args):
    info = read(args.run / "run.json")
    smoke = args.store is None
    if info["status"] != "completed" or (info["scope"] == "smoke") != smoke:
        raise ValueError("Expected completed training with matching scope")
    records = read(args.run / "checkpoints.json")
    subset = args.select or (["all"] if smoke else ["last"])
    if subset == ["last"]:
        records = records[-1:]
    elif subset != ["all"]:
        records = [r for r in records if r["file"] in subset]
        if len(records) != len(subset):
            raise ValueError("Unknown or duplicate checkpoint")
    split, profiles = STAGES[args.stage]
    if smoke and args.stage != "final":
        raise ValueError("Synthetic runs only support the final smoke check")
    prepared = selection(args.store, split, False)
    for key in ("states", "revision", "fixture_sha256"):
        if not smoke and prepared[0][key] != info[key]:
            raise ValueError("Store differs from the training manifest")
    workers, batch = (1, 1) if args.stage == "latency" else (args.workers, args.batch)
    for record in records:
        policy = policy_for(args, info, record)
        folder = policy.parent / args.stage
        if folder.exists():
            saved = read(folder / "summary.json")
            if saved["policy_sha256"] != sha(policy) or saved["xml_sha256"] != sha(args.xml):
                raise ValueError("Cached replay and input hashes differ")
            continue
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            pending = Path(tmp) / "pending"
            result = evaluate(
                policy, args.xml, pending, args.store, workers, split, profiles, batch, prepared=prepared
            )
            if result["states"] != info["states"]:
                raise ValueError("Evaluation store differs from training store")
            pending.rename(folder)
        print(
            f"{record['file']} {args.stage} failed={result['profiles']['nominal']['failed']}",
            file=sys.stderr,
            flush=True,
        )
    return {"run": str(args.run), "stage": args.stage, "scored": len(records)}
