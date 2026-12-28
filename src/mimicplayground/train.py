"""One isolated training process, observed from outside the training framework."""

import csv
import json
import math
import os
import platform
import re
import signal
import subprocess
import time
from pathlib import Path
from statistics import median

import yaml

from .data import library, sha, smoke_store
from .evaluate import PROTOCOL, save

METHODS = {"partymimic": "PartyMimic", "mimicnow": "MimicNow", "xmimic": "xmimic"}
TIMES = [15, 30, 60, 120, 180, 300, 600, 900, 1200, 1500, 1770]
CKPT = re.compile(r"(?:ckpt_\d+\.(?:pt|npz)|at_\d+s\.pt|final\.pt)$")


def command(method, root, py, store, out, seed, smoke, recipe="official", cache=None):
    extended = recipe == "budget30"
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
        return base + ["--iterations", "1000000" if extended else "12000", "--ckpt_minutes", "0.5"]
    if method == "mimicnow":
        cfg = yaml.safe_load((root / "configs/mimicnow.yaml").read_text())
        cfg.update(
            motion_dir=str(store),
            adaptive_actor_taxonomy=str(store / "curricula/bones_seed_categories.json"),
            checkpoint_seconds=list(range(30, 1800, 30)) if extended else TIMES,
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
            "1800" if extended else "900",
            "--run-dir",
            str(run),
            "--cache-dir",
            str(cache or out.parent / "mn_cache"),
        ]
    if method != "xmimic":
        raise ValueError("Unknown training method")
    return [
        py,
        "-u",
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
        "1000000" if extended else "1150",
        "--max_minutes",
        "0",
        # At the calibrated H100 rate, 600 updates give approximately one save per 30 s.
        *(["--ckpt_every", "600"] if extended else []),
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
                    # All three upstream writers publish by atomic rename. Use the same
                    # durability boundary for each and count the filesystem latency.
                    with path.open("rb") as checkpoint:
                        os.fsync(checkpoint.fileno())
                    directory = os.open(weights, os.O_DIRECTORY)
                    try:
                        os.fsync(directory)
                    finally:
                        os.close(directory)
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


def environment(py, env):
    probe = """import importlib.metadata as meta, json, sys
packages = {}
for package in meta.distributions():
    packages.setdefault(package.name, package.version)
print(json.dumps({"python": sys.version, "packages": packages}))
"""
    result = json.loads(subprocess.check_output([py, "-c", probe], env=env, text=True))
    keys = (
        "CUDA_VISIBLE_DEVICES",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "TORCHINDUCTOR_COMPILE_THREADS",
        "XDG_CACHE_HOME",
        "NVCC",
        "DK_ENGINE",
        "ISAACSIM_ASSET_ROOT",
        "PYTHONPYCACHEPREFIX",
    )
    return {
        **result,
        "platform": platform.platform(),
        "variables": {k: env[k] for k in keys if k in env},
        "driver": subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                env["CUDA_VISIBLE_DEVICES"],
                "--query-gpu=driver_version",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip(),
    }


def training_metrics(root, method):
    """Audit measured loss, gradient and speed columns, including early warmup rows."""
    with (root / "weights/train_log.csv").open() as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("No training log rows")
    # XMimic bones1 disables the collection reward and deliberately logs NaN for sim_r and ep_ret.
    keys = (
        ("wm", "wm8", "pi", "v", "gn")
        if method == "xmimic"
        else ("wm_loss", "wm_err8", "pi_loss", "v_loss", "pi_gradnorm", "sim_rew")
    )
    for r in rows:
        if float(r.get("nonfinite", 0)) or not all(math.isfinite(float(r[k])) for k in (*keys, "it_per_s")):
            raise ValueError(f"Nonfinite training statistics at iteration {r['iteration']}")
    return {
        "last_logged_iteration": int(rows[-1]["iteration"]),
        "logged_steps": int(float(rows[-1]["sim_steps"])),
        "median_iters_s": median(float(r["it_per_s"]) for r in rows),
    }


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
    meta = {"states_sha256": "synthetic-v1", "revision": "smoke"} if smoke else library(store)[0]
    if not smoke:
        if not (store / "evaluation.npz").is_file():
            raise ValueError("Prepare the evaluation fixture first")
        if args.method == "xmimic" and not (store / "compact/meta.json").is_file():
            raise ValueError("Build the XMimic compact store first")
    out.mkdir(parents=True, exist_ok=False)
    if smoke:
        smoke_store(store)
    cache = args.cache.resolve() if args.cache else None
    cmd = command(args.method, root, py, store, out, args.seed, smoke, args.recipe, cache)
    save(out / "environment.json", environment(py, env))
    info = {
        "method": args.method,
        "seed": args.seed,
        "scope": "smoke" if smoke else "bones129k",
        "gpu": gpu,
        "commit": commit,
        "command": cmd,
        "states": meta["states_sha256"],
        "revision": meta["revision"],
        "fixture_sha256": None if smoke else sha(store / "evaluation.npz"),
        "recipe": args.recipe,
        "protocol": PROTOCOL,
        "adapter_sha256": sha(__file__),
        "party_loader_sha256": sha("tools/party_train.py") if args.method == "partymimic" else None,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "budget_s": 1800,
        "status": "running",
    }
    save(out / "run.json", info)
    try:
        found = monitor(cmd, root, out, env, 1800)
    except BaseException:
        save(out / "run.json", info | {"status": "failed"})
        raise
    info.update(status="completed", finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    save(out / "run.json", info)
    return {"out": str(out), "checkpoints": len(found), "last_s": found[-1]["seconds"]}
