"""Rank only complete, comparable runs. No synthetic data in the official boards."""

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

from .data import CLIPS, sha
from .evaluate import evaluate, save


def read(path):
    return json.loads(path.read_text())


def score_run(args):
    root = args.run
    info = read(root / "run.json")
    if info["status"] != "completed":
        raise ValueError("Expected completed training")
    if (info["scope"] == "smoke") != (args.store is None):
        raise ValueError("Evaluation store must match training scope")
    records = read(root / "checkpoints.json")
    for record in records:
        source = root / "weights" / record["file"]
        folder = root / "eval" / source.name
        if sha(source) != record["sha256"]:
            raise ValueError("Checkpoint digest changed")
        if (folder / "result.json").exists():
            continue
        folder.parent.mkdir(parents=True, exist_ok=True)
        # Commit a complete checkpoint evaluation at once. An interrupted replay
        # can be retried without disturbing earlier completed checkpoints.
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            pending = Path(tmp) / "pending"
            policy = pending / "policy.onnx"
            cmd = [str(args.python.absolute()), "tools/export.py", info["method"], str(source), str(policy)]
            if args.party:
                cmd.extend(["--party", str(args.party)])
            subprocess.run(cmd, check=True, stdout=sys.stderr)
            result = evaluate(policy, args.xml, pending / "replay", args.store, args.workers)
            if result["states"] != info["states"]:
                raise ValueError("Evaluation store differs from training store")
            save(pending / "result.json", result | record)
            pending.rename(folder)
    return {"run": str(root), "scored": len(records)}


def load_runs(roots, smoke):
    identity = None
    for root in roots:
        info = read(root / "run.json")
        scope = "smoke" if smoke else "bones129k"
        if info["scope"] != scope or info["status"] != "completed" or info["budget_s"] != 1800:
            raise ValueError(f"Wrong scope, status or budget for {root}")
        if not smoke and "H100" not in info["gpu"]:
            raise ValueError("Wrong GPU")
        rows = []
        for ck in read(root / "checkpoints.json"):
            d = read(root / "eval" / ck["file"] / "result.json")
            if any(ck[k] != d[k] for k in ("seconds", "sha256", "file")) or not 0 < d["seconds"] <= 1800:
                raise ValueError("Untimed or inconsistent checkpoint")
            if d["scope"] != scope or d["count"] != (4 if smoke else CLIPS) or d["states"] != info["states"]:
                raise ValueError("Incomplete or mismatched evaluation")
            tag = tuple(d[k] for k in ("states", "protocol", "xml_sha256", "mujoco", "ort"))
            if identity is not None and tag != identity:
                raise ValueError("Incompatible protocols")
            identity = tag
            n, r = d["profiles"]["nominal"], d["profiles"]["dr"]
            values = {
                "seconds": d["seconds"],
                "failed": n["failed"],
                "mpjpe_mm": n["mpjpe_mm"],
                "joint_deg": n["joint_mae_deg"],
                "dr_failed": r["failed"],
                "dr_mpjpe_mm": r["mpjpe_mm"],
                "saturation": r["saturation"],
                "rate": r["target_rate_rad_s"],
            }
            if not all(math.isfinite(x) and x >= 0 for x in values.values()):
                raise ValueError("Invalid metrics")
            rows.append(
                dict(run=str(root), method=info["method"], seed=info["seed"], file=ck["file"], **values)
            )
        if not rows:
            raise ValueError("Empty checkpoint list")
        yield sorted(rows, key=lambda x: x["seconds"])


def dominates(a, b):
    keys = ("seconds", "mpjpe_mm", "joint_deg", "dr_failed", "dr_mpjpe_mm", "saturation", "rate")
    return all(a[k] <= b[k] for k in keys) and any(a[k] < b[k] for k in keys)


def boards(runs, gates=None):
    speed, fixed, passed = [], [], []
    for rows in runs:
        last = rows[-1]
        fixed.append(last)
        covered = [r for r in rows if r["failed"] == 0]
        passed.extend(covered)
        t = next((r["seconds"] for r in covered if gates and all(r[k] <= v for k, v in gates.items())), None)
        speed.append(
            {
                "run": last["run"],
                "method": last["method"],
                "seed": last["seed"],
                "time_to_coverage_s": covered[0]["seconds"] if covered else None,
                "time_to_quality_s": t,
            }
        )
    speed.sort(key=lambda x: x["time_to_quality_s" if gates else "time_to_coverage_s"] or math.inf)
    fixed.sort(key=lambda x: (x["failed"], x["mpjpe_mm"]))
    front = [b for b in passed if not any(dominates(a, b) for a in passed)]
    return {"gates": gates, "speedrun": speed, "fixed_budget": fixed, "pareto": front}
