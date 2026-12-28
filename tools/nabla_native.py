"""Run the pinned six-hour BONES recipe outside the fixed-budget leaderboard."""

import argparse
import json
import subprocess
from pathlib import Path

from mimicplayground import execution
from mimicplayground.data import sha
from mimicplayground.evaluate import save
from mimicplayground.nabla_audit import training_metrics
from mimicplayground.train import train

REVISION = "bfbb2a6773b4776c17402a34a93ec7589d9c7c18"


def timeline(checkpoints, stamps):
    """Pair each durable actor with the exact upstream pre-save training clock."""
    entries = []
    for ckpt, stamp in zip(checkpoints, stamps, strict=True):
        entry = {
            "file": ckpt["file"],
            "sha256": ckpt["sha256"],
            "observer_s": ckpt["seconds"],
            "trainer_s": stamp["trainer_s"],
            "updates": stamp["updates"],
            "env_steps": stamp["env_steps"],
        }
        if (
            entry["file"] != f"ckpt_{entry['updates']:06d}.npz"
            or not 0 < entry["trainer_s"] <= entry["observer_s"]
            or any(
                entry[k] <= (entries[-1][k] if entries else 0)
                for k in ("trainer_s", "observer_s", "updates", "env_steps")
            )
        ):
            raise ValueError("Inconsistent native checkpoint clocks")
        entries.append(entry)
    if not entries:
        raise ValueError("No native checkpoints")
    candidates = {
        key: {
            str(limit): next((r["file"] for r in reversed(entries) if r[key] <= limit), None)
            for limit in (1800, 10800, 21600)
        }
        for key in ("observer_s", "trainer_s")
    }
    return {
        "timing_eligible": False,
        "checkpoints": entries,
        "last_at_or_before": candidates,
        "final": entries[-1]["file"],
    }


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
            "devices": 1,
            "num_envs": 4096,
            "horizon": 64,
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
        checkpoints = json.loads((out / "checkpoints.json").read_text())
        with (weights / "checkpoint_clocks.jsonl").open() as stamps:
            clocks = timeline(checkpoints, map(json.loads, stamps))
        steps_per_update = cfg["num_envs"] * cfg["horizon"]
        if any(row["env_steps"] != row["updates"] * steps_per_update for row in clocks["checkpoints"]):
            raise ValueError("Inconsistent native environment step count")
        last = checkpoints[-1]
        # The upstream logger numbers updates from zero and writes every tenth update.
        if (
            not 0 < done - metrics["last_logged_iteration"] <= 10
            or not 21600 <= last["seconds"] <= info["observer_limit_s"]
            or clocks["checkpoints"][-1]["trainer_s"] < 21600
            or last["file"] != f"ckpt_{done:06d}.npz"
            or sha(weights / last["file"]) != last["sha256"]
            or not (weights / "ckpt" / f"it_{done:06d}.pkl").stat().st_size
        ):
            raise ValueError("The native run lacks a verified final checkpoint")
        save(out / "native_timeline.json", clocks)
        info.update(
            status="completed",
            native_updates=done,
            native_wrapper_sha256=sha(__file__),
            native_timeline_sha256=sha(out / "native_timeline.json"),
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
    execution.configure(parser)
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
