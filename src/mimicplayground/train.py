"""One isolated training process, observed from outside the training framework."""

import os
import re
import signal
import subprocess
import time
from pathlib import Path

import yaml

from .data import library, sha, smoke_store
from .evaluate import save

METHODS = {"partymimic": "PartyMimic", "mimicnow": "MimicNow", "xmimic": "xmimic"}
TIMES = [15, 30, 60, 120, 180, 300, 600, 900, 1200, 1500, 1770]
CKPT = re.compile(r"(?:ckpt_\d+\.(?:pt|npz)|at_\d+s\.pt|final\.pt)$")


def command(method, root, py, store, out, seed, smoke):
    run = out / "weights"
    if method == "partymimic":
        base = [
            py,
            "-u",
            str(Path("tools/party_train.py").resolve()),
            str(root),
            "--robot",
            "g1mj",
            "--seed",
            str(seed),
            "--log_dir",
            str(run),
            "--motion_dir",
            str(store),
        ]
        if smoke:
            return base + [
                "--iterations",
                "3",
                "--num_envs",
                "64",
                "--buffer_steps",
                "96",
                "--warmup_steps",
                "24",
                "--wm_batch",
                "64",
                "--pi_batch",
                "64",
                "--wm_batches",
                "1",
                "--horizon",
                "8",
                "--log_every",
                "1",
                "--ckpt_every",
                "2",
            ]
        return base + ["--iterations", "1000000", "--ckpt_minutes", "0.5", "--max_hours", "0.5"]
    if method == "mimicnow":
        cfg = yaml.safe_load((root / "configs/mimicnow.yaml").read_text())
        cfg.update(
            motion_dir=str(store),
            adaptive_actor_taxonomy=str(store / "curricula/bones_seed_categories.json"),
            checkpoint_seconds=TIMES,
        )
        (out / "recipe.yaml").write_text(yaml.safe_dump(cfg))
        return [
            py,
            "scripts/train.py",
            "--config",
            str(out / "recipe.yaml"),
            "--seed",
            str(seed),
            "--max-wall-seconds",
            "1800",
            "--run-dir",
            str(run),
            "--cache-dir",
            str(out.parent / "mn_cache"),
        ]
    return [
        py,
        "train.py",
        "--form",
        "bones1",
        "--bones_store",
        str(store),
        "--seed",
        str(seed),
        "--log_dir",
        str(run),
        "--iterations",
        "1150",
        "--max_minutes",
        "0",
    ]


def stop(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def monitor(cmd, root, out, env, budget):
    weights = out / "weights"
    seen = set()
    found = []
    with (out / "train.log").open("x") as log:
        start = time.monotonic()
        proc = subprocess.Popen(
            cmd, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            while True:
                status = proc.poll()
                for path in sorted(weights.glob("*")):
                    if path.name in seen or not CKPT.fullmatch(path.name):
                        continue
                    seen.add(path.name)
                    elapsed = time.monotonic() - start
                    if elapsed <= budget:
                        found.append({"file": path.name, "seconds": elapsed, "sha256": sha(path)})
                        save(out / "checkpoints.json", found)
                if status is not None:
                    if status:
                        raise RuntimeError(f"Training exited with {status}. See {out / 'train.log'}")
                    break
                if time.monotonic() - start >= budget:
                    break
                time.sleep(0.05)
        finally:
            stop(proc)
    if not found:
        raise RuntimeError("No checkpoint saved within the wall clock budget")
    return found


def train(args):
    out = args.out.resolve()
    root = (args.repo or Path("external") / METHODS[args.method]).resolve()
    py = str(args.python.absolute())
    smoke = args.smoke
    if smoke and args.method != "partymimic":
        raise ValueError("GPU smoke uses PartyMimic")
    if not smoke and not args.store:
        raise ValueError("Pass --store for a full run")
    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    if not env["CUDA_VISIBLE_DEVICES"] or "," in env["CUDA_VISIBLE_DEVICES"]:
        raise ValueError("Expose exactly one GPU")
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            env["CUDA_VISIBLE_DEVICES"],
            "--query-gpu=name,memory.total,uuid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    if not smoke and ("H100" not in gpu or not 78000 <= int(gpu.split(",")[1]) <= 84000):
        raise ValueError("Full protocol requires one H100 80 GB")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    store = out / "synthetic" if smoke else args.store.resolve()
    states = "synthetic-v1" if smoke else library(store)[0]["states_sha256"]
    out.mkdir(parents=True, exist_ok=False)
    if smoke:
        smoke_store(store)
    cmd = command(args.method, root, py, store, out, args.seed, smoke)
    info = {
        "method": args.method,
        "seed": args.seed,
        "scope": "smoke" if smoke else "bones129k",
        "gpu": gpu,
        "commit": commit,
        "command": cmd,
        "states": states,
        "budget_s": 1800,
        "status": "running",
    }
    save(out / "run.json", info)
    try:
        found = monitor(cmd, root, out, env, 1800)
    except BaseException:
        save(out / "run.json", info | {"status": "failed"})
        raise
    save(out / "run.json", info | {"status": "completed"})
    return {"out": str(out), "checkpoints": len(found), "last_s": found[-1]["seconds"]}
