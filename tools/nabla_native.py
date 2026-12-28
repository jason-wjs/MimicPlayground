"""Run the pinned six-hour BONES recipe outside the fixed-budget leaderboard."""

import argparse
import json
import subprocess
from pathlib import Path

from mimicplayground.data import sha
from mimicplayground.evaluate import save
from mimicplayground.nabla import training_metrics
from mimicplayground.train import train

REVISION = "bfbb2a6773b4776c17402a34a93ec7589d9c7c18"


def finish(out):
    """The observer's timeout can stop training after a partial set of checkpoints."""
    manifest = out / "run.json"
    info = json.loads(manifest.read_text())
    if info["status"] != "validating" or info["recipe"] != "native6h":
        raise ValueError("Expected a pending native run")
    try:
        weights = out / "weights"
        cfg = json.loads((weights / "config.json").read_text())
        expected = {
            "git_commit": REVISION,
            "git_dirty": False,
            "seed": info["seed"],
            "hours": 6,
            "ws_shards": 8,
            "ws_swap": 2000,
            "ckpt_every": 250,
            "lr_decay_steps": 52000,
            "resume": None,
        }
        if (
            info["timing_eligible"] is not False
            or info["budget_s"] != 21600
            or info["commit"] != REVISION
            or any(cfg[k] != v for k, v in expected.items())
        ):
            raise ValueError("Unexpected native training configuration")
        done = int((weights / "DONE").read_text())
        metrics = training_metrics(out)
        last = json.loads((out / "checkpoints.json").read_text())[-1]
        # The upstream logger numbers updates from zero and writes every tenth update.
        if (
            not 0 < done - metrics["last_logged_iteration"] <= 10
            or not 21600 <= last["seconds"] <= info["observer_limit_s"]
            or last["file"] != f"ckpt_{done:06d}.npz"
            or sha(weights / last["file"]) != last["sha256"]
            or not (weights / "ckpt" / f"it_{done:06d}.pkl").stat().st_size
        ):
            raise ValueError("The native run lacks a verified final checkpoint")
        info.update(
            status="completed",
            native_updates=done,
            native_wrapper_sha256=sha(__file__),
            training_metrics=metrics,
        )
        save(manifest, info)
    except BaseException:
        save(manifest, info | {"status": "failed"})
        raise
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("external/NablaMimic"))
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--python", type=Path, required=True)
    parser.set_defaults(method="nablamimic", recipe="official", smoke=False)
    args = parser.parse_args()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.repo, text=True)
    if commit.strip() != REVISION:
        parser.error("Use the pinned NablaMimic checkout from tools/upstreams.sh")
    subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=args.repo, check=True)
    result = train(args, native_nabla=True)
    print(json.dumps(result | finish(args.out), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
