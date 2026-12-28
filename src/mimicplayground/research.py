"""Fixed-update XMimic ablations on the full BONES library, outside the timed leaderboard."""

import argparse
import csv
import fcntl
import json
import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from . import train
from .data import CLIPS, library, sha
from .evaluate import save
from .train import environment, monitor, training_metrics

PROTOCOL = "research-fixed-updates-v1"
# The fused chain and body-feature world model do not support action delay.
# Both sides of the delay contrast use the generic step, with neither body feature.
GENERIC_OPTS = "cbsplit4,ffiwm,ffiwmfit,elubf16,once"
# Both delay arms step actuators and search contacts every 5 ms. Without common PD
# randomization the no-delay arm would use a different, fused physics path.
# Reference starts lack a_prev2 and delay_sub on this upstream revision.
GENERIC = (
    "--wm_body",
    "",
    "--pi_body",
    "0",
    "--body_every",
    "1",
    "--body_margin",
    "0",
    "--dr_pd",
    "0.15",
    "--pi_ref_share",
    "0",
)
JOINT = ("--w_q_track", "0.3")
DELAY = ("--delay_max_substeps", "4")
VARIANTS = {
    "control": (),
    "joint": JOINT,
    "hard-moments": ("--practice_moments", "0:0.3,850:0.4"),
    "delay-control": GENERIC,
    "delay": GENERIC + DELAY,
    "delay-joint": GENERIC + DELAY + JOINT,
}


def deadline_seconds(deadline):
    end = datetime.fromisoformat(deadline)
    if end.utcoffset() is None:
        raise ValueError("An absolute deadline with a UTC offset is required")
    remaining = int(end.timestamp() - time.time())
    if remaining < 60:
        raise ValueError("Less than one minute remains before the deadline")
    return remaining


def command(python, store, out, variant, seed, updates, interval):
    if seed < 0 or updates <= 0 or interval <= 0 or updates % interval:
        raise ValueError("Use a nonnegative seed and a positive checkpoint interval dividing updates")
    if interval % 50:
        raise ValueError("The bones1 learner publishes checkpoints on 50-update chunk boundaries")
    flags = VARIANTS[variant]
    env = {"XMIMIC_FAST_OPTS": GENERIC_OPTS} if "--wm_body" in flags else {}
    return [
        str(python),
        "-u",
        "train.py",
        "--form",
        "bones1",
        "--bones_store",
        str(store),
        "--seed",
        str(seed),
        "--log_dir",
        str(out / "weights"),
        "--iterations",
        str(updates),
        "--max_minutes",
        "0",
        "--ckpt_every",
        str(interval),
        *flags,
    ], env


def gpu_info(device, grace_s=0):
    """A completed CUDA process can release its file lock before the driver frees its memory."""
    end = time.monotonic() + grace_s
    while True:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                device,
                "--query-gpu=name,memory.total,uuid,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        spec, used, util = raw.rsplit(",", 2)
        if int(used) <= 32 and int(util) == 0:
            break
        remaining = end - time.monotonic()
        if remaining <= 0:
            raise RuntimeError("GPU is occupied")
        time.sleep(min(0.5, remaining))
    if "H100" not in spec or not 78000 <= int(spec.split(",")[1]) <= 84000:
        raise RuntimeError("This preset targets an H100 80 GB")
    return spec


def utc():
    return datetime.now(UTC).isoformat(timespec="seconds")


def lock_gpu(lock, wait_s, deadline):
    """Keep the same lock open from the availability check until the subprocess has exited."""
    if wait_s < 0:
        raise ValueError("Lock wait must be nonnegative")
    if not wait_s:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return
    remaining = min(deadline_seconds(deadline) - 60, wait_s)
    # Linux flock locks the open file description. The parent holds that same descriptor.
    fd = lock.fileno()
    result = subprocess.run(["flock", "-w", str(remaining), str(fd)], check=False, pass_fds=(fd,))
    if result.returncode:
        raise BlockingIOError("GPU lock unavailable")


def timing(out, records):
    """The external time includes compilation even when XMimic starts its own clock later."""
    with (out / "weights/train_log.csv").open() as f:
        final = list(csv.DictReader(f))[-1]
    return {
        "reported_compile_s": json.loads((out / "weights/compile.json").read_text())["compile_s"],
        "training_clock_s": float(final["wall_min"]) * 60,
        "first_checkpoint_s": records[0]["seconds"],
        "last_checkpoint_s": records[-1]["seconds"],
    }


def run(args):
    started = time.monotonic()
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not device.isascii() or not device.isdecimal() or str(int(device)) != device:
        raise ValueError("Set CUDA_VISIBLE_DEVICES to one physical GPU index")
    deadline_seconds(args.deadline)
    root, store, out = args.repo.resolve(), args.store.resolve(), args.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    python = args.python.absolute()
    cmd, overrides = command(python, store, out, args.variant, args.seed, args.updates, args.interval)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("WANDB_", "XMIMIC_"))}
    env.update(overrides, WANDB_MODE="disabled", PYTHONDONTWRITEBYTECODE="1")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if not (store / "compact/meta.json").is_file():
        raise ValueError("Build the compact BONES store first")
    meta = library(store)[0]
    if meta.get("dataset") != "bones-studio/seed" or meta.get("motion_count") != CLIPS:
        raise ValueError("Expected the full BONES-SEED store for this research protocol")
    fixture = sha(store / "evaluation.npz")
    args.lock_dir.mkdir(parents=True, exist_ok=True)
    with (args.lock_dir / f"gpu{device}.lock").open("a") as lock:
        prepared = time.monotonic()
        lock_gpu(lock, args.lock_wait, args.deadline)
        locked = time.monotonic()
        grace = min(5, max(0, args.lock_wait - (locked - prepared)))
        gpu = gpu_info(device, grace)
        runtime = environment(str(python), env)
        budget = deadline_seconds(args.deadline) - 15
        out.mkdir(parents=True, exist_ok=False)
        save(out / "environment.json", runtime)
        info = {
            "method": "xmimic",
            "scope": "bones129k",
            "seed": args.seed,
            "gpu": gpu,
            "recipe": f"research-{args.variant}",
            "protocol": PROTOCOL,
            "iterations": args.updates,
            "commit": commit,
            "adapter_sha256": sha(__file__),
            "monitor_sha256": sha(train.__file__),
            "preparation_s": prepared - started,
            "lock_wait_s": locked - prepared,
            "command": cmd,
            "overrides": overrides,
            "states": meta["states_sha256"],
            "revision": meta["revision"],
            "fixture_sha256": fixture,
            "budget_s": budget,
            "deadline": args.deadline,
            "status": "running",
            "started_utc": utc(),
        }
        save(out / "run.json", info)
        try:
            records = monitor(["timeout", "-k", "7s", str(budget - 10), *cmd], root, out, env, budget)
            stats = training_metrics(out, "xmimic")
            actual = [int(Path(ck["file"]).stem.removeprefix("ckpt_")) for ck in records]
            if actual != list(range(args.interval, args.updates + 1, args.interval)):
                raise ValueError("Incomplete fixed-update checkpoint sequence")
            stats.update(timing(out, records))
        except BaseException:
            save(out / "run.json", info | {"status": "failed", "finished_utc": utc()})
            raise
        save(out / "run.json", info | {"status": "completed", "finished_utc": utc(), "stats": stats})
        return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("python", "store", "out", "lock-dir"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--repo", type=Path, default=Path("external/xmimic"))
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--updates", type=int, required=True)
    p.add_argument("--interval", type=int, required=True)
    p.add_argument("--lock-wait", type=int, default=0, help="Seconds to wait for a previous run")
    p.add_argument("--deadline", required=True, help="Absolute ISO 8601 time with UTC offset")
    print(json.dumps(run(p.parse_args())))


if __name__ == "__main__":
    main()
