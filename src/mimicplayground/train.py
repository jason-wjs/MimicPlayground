"""One isolated training process, observed from outside the training framework."""

import csv
import json
import math
import os
import platform
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

import yaml

from . import adapter as external
from . import disk_pool, execution
from .adapter import METHODS
from .catalog import BONES, FULL, for_store
from .data import library, sha, smoke_store
from .evaluate import save

TIMES = [15, 30, 60, 120, 180, 300, 600, 900, 1200, 1500, 1770]
PARTY_FULL_LAYOUT = "stream-fp32"
CKPT = re.compile(r"(?:ckpt_\d+\.(?:pt|npz)|at_\d+s\.pt|final\.pt)$")


def command(
    method,
    root,
    py,
    store,
    out,
    seed,
    smoke,
    recipe="official",
    cache=None,
    *,
    dataset=BONES,
    duration=None,
    layout=None,
    adapter=None,
):
    script = external.resolve(method, adapter)
    if recipe == "study":
        choices = {"mimicnow": {"stream"}, "partymimic": {"stream-fp32", "compact-qd"}, "xmimic": set()}
        if smoke or method not in choices or (layout and layout not in choices[method]):
            raise ValueError("Unsupported method, data or layout for a training study")
        if type(duration) is not int or not 60 <= duration <= 86400:
            raise ValueError("A study requires a duration between 60 and 86400 seconds")
    elif recipe not in ("official", "budget30") or duration is not None or layout is not None:
        raise ValueError("Duration and layout overrides require --recipe study")
    if script:
        return external.train(script, py, store, out / "weights", seed, smoke, recipe)
    if method == "nablamimic":
        if dataset is not BONES:
            raise ValueError("NablaMimic requires BONES-129K")
        from .nabla import command as nabla_command

        return nabla_command(root, py, store, out, seed, smoke, recipe, cache)
    extended = recipe != "official"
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
        if layout or dataset is FULL:
            base.append("--" + (layout or PARTY_FULL_LAYOUT))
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
            checkpoint_seconds=list(range(30, duration or 1800, 30)) if extended else TIMES,
        )
        (out / "recipe.yaml").write_text(yaml.safe_dump(cfg))
        return [
            py,
            str(Path("tools/mimicnow_stream.py").resolve())
            if dataset is FULL or layout
            else "scripts/train.py",
            "--config",
            str(out / "recipe.yaml"),
            "--seed",
            str(seed),
            "--max-wall-seconds",
            str(duration or 1800) if extended else "900",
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
        str(Path("tools/full_xmimic.py").resolve()) if dataset is FULL else "train.py",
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
        if "MPLAY_METHOD" in env:
            env = env | {"MPLAY_START_MONOTONIC": str(start)}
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
                    try:
                        disk_pool.check_floor()
                    except OSError as exc:
                        print(f"Disk warning during training: {exc}", file=sys.stderr, flush=True)
                    # The training adapters publish by atomic rename. Use the same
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
        "JAX_PLATFORMS",
        "JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS",
        "JAX_EMBEDDED_CONSTANTS_MAX_BYTES",
        "XLA_PYTHON_CLIENT_PREALLOCATE",
        "XLA_PYTHON_CLIENT_ALLOCATOR",
        "XLA_CLIENT_MEM_FRACTION",
        "DK_CACHE_DIR",
        "JAX_COMPILATION_CACHE_DIR",
        "ISAACSIM_ASSET_ROOT",
        "PYTHONPYCACHEPREFIX",
    )
    return {
        **result,
        "platform": platform.platform(),
        "variables": {k: env[k] for k in keys if k in env},
        "driver": None
        if not env["CUDA_VISIBLE_DEVICES"]
        else subprocess.check_output(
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
    if method == "nablamimic":
        from .nabla_audit import training_metrics as audit

        return audit(root)
    with (root / "weights/train_log.csv").open() as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("No training log rows")
    if method not in METHODS:
        return external.metrics(rows)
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


def process_environment(method):
    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    if method not in METHODS:
        env["MPLAY_METHOD"] = method
    if method == "nablamimic":
        # Keep the incoming 8-shard set allocatable during a working-set change.
        env.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "cuda_async")
        env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    return env


def train(args, *, native_nabla=False):
    from contextlib import ExitStack

    with ExitStack() as leases:
        return _train(args, leases, native_nabla=native_nabla)


def _train(args, leases, *, native_nabla):
    script = external.resolve(args.method, getattr(args, "adapter", None))
    if script and not args.repo:
        raise ValueError("Specify the upstream checkout with --repo for an external adapter")
    if native_nabla and (args.method != "nablamimic" or args.recipe != "official" or args.smoke):
        raise ValueError("The native six-hour observer requires the original NablaMimic recipe")
    out = args.out.resolve()
    root = (args.repo or Path("external") / METHODS[args.method]).resolve()
    py = str(args.python.absolute())
    smoke = args.smoke
    if smoke and args.method != "partymimic" and not script:
        raise ValueError("GPU smoke uses PartyMimic")
    if not smoke and not args.store:
        raise ValueError("Pass --store for a full run")
    env = process_environment(args.method)
    cpu_smoke = smoke and script is not None
    if cpu_smoke:
        if getattr(args, "gpu_lock", None) or getattr(args, "sample_gpu", None):
            raise ValueError("External smoke uses CPU only. Omit GPU lock and telemetry")
        env["CUDA_VISIBLE_DEVICES"] = ""
    elif not env["CUDA_VISIBLE_DEVICES"] or "," in env["CUDA_VISIBLE_DEVICES"]:
        raise ValueError("Expose exactly one GPU")
    gpu = (
        None
        if cpu_smoke
        else subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                env["CUDA_VISIBLE_DEVICES"],
                "--query-gpu=name,memory.total,uuid",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
    )
    if not smoke and ("H100" not in gpu or not 78000 <= int(gpu.split(",")[1]) <= 84000):
        raise ValueError("Full protocol requires one H100 80 GB")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if script and not smoke:
        subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=root, check=True)
    store = out / "synthetic" if smoke else args.store.resolve()
    meta = {"states_sha256": "synthetic-v1", "revision": "smoke"} if smoke else library(store)[0]
    dataset = BONES if smoke else for_store(meta)
    if not smoke:
        if not (store / "evaluation.npz").is_file():
            raise ValueError("Prepare the evaluation fixture first")
        if args.method == "xmimic" and not (store / "compact/meta.json").is_file():
            raise ValueError("Build the XMimic compact store first")
        if dataset is FULL and args.method == "xmimic":
            from .full import verify_compact

            verify_compact(store)
    out.mkdir(parents=True, exist_ok=False)
    if smoke:
        smoke_store(store)
    cache = args.cache.resolve() if args.cache else None
    duration, layout = getattr(args, "duration", None), getattr(args, "layout", None)
    if args.method == "nablamimic" and not smoke:
        from . import nabla_cache, shared_cache

        cache = leases.enter_context(shared_cache.reader(cache or store / "nabla"))
        if os.path.lexists(cache / shared_cache.INDEX):
            scene = root / "third_party/mujoco_menagerie/unitree_g1/scene_mjx.xml"
            shared_cache.check(cache, nabla_cache.cache_identity(store, scene, meta))
    cmd = command(
        args.method,
        root,
        py,
        store,
        out,
        args.seed,
        smoke,
        args.recipe,
        cache,
        dataset=dataset,
        duration=duration,
        layout=layout,
        adapter=script,
    )
    save(out / "environment.json", environment(py, env))
    info = {
        "method": args.method,
        "seed": args.seed,
        "scope": "smoke" if smoke else dataset.scope,
        "gpu": gpu,
        "commit": commit,
        "command": cmd,
        "states": meta["states_sha256"],
        "revision": meta["revision"],
        "fixture_sha256": None if smoke else sha(store / "evaluation.npz"),
        "recipe": args.recipe,
        "protocol": dataset.protocol,
        "adapter_sha256": sha(__file__),
        "party_loader_sha256": sha("tools/party_train.py") if args.method == "partymimic" else None,
        "budget_s": 1800,
        "status": "ready",
    }
    if script:
        info.update(external_adapter_sha256=sha(script), adapter_contract_sha256=sha(external.__file__))
    if dataset is FULL:
        info.update(index_sha256=meta["index_sha256"], names_sha256=meta["names_sha256"])
        if args.method == "xmimic":
            info["full_loader_sha256"] = sha("tools/full_xmimic.py")
        elif args.method == "mimicnow":
            info["full_loader_sha256"] = sha("tools/mimicnow_stream.py")
        elif args.method == "partymimic":
            info["training_reference"] = PARTY_FULL_LAYOUT
    if args.recipe == "study":
        info.update(budget_s=duration, timing_eligible=False)
        if layout:
            info["training_reference"] = layout
        if layout == "stream":
            info["full_loader_sha256"] = sha("tools/mimicnow_stream.py")
    if args.method == "nablamimic":
        info.update(
            nabla_train_sha256=sha("tools/nabla_train.py"),
            nabla_adapter_sha256=sha(Path(__file__).with_name("nabla.py")),
            nabla_cache_sha256=sha((cache or store / "nabla") / "index.json"),
        )
    if native_nabla:
        # The upstream time limit starts after initialization. The outer observer
        # includes startup and allows up to twenty minutes for initialization.
        info.update(recipe="native6h", budget_s=21600, observer_limit_s=22800, timing_eligible=False)
    del meta
    budget = info.get("observer_limit_s", info["budget_s"])
    gpu_id = env["CUDA_VISIBLE_DEVICES"]
    interval = getattr(args, "sample_gpu", None)
    deadline = getattr(args, "release_by", None)
    if deadline:
        info["release_by"] = deadline
    if interval is not None:
        info["gpu_sample_interval_s"] = interval
        info["execution_sha256"] = sha(execution.__file__)
    save(out / "run.json", info)
    try:
        disk_pool.check_floor()
        with (
            execution.reserve(
                gpu_id,
                budget,
                lock=getattr(args, "gpu_lock", None),
                wait=getattr(args, "wait_seconds", 0),
                deadline=deadline,
            ) as waited,
            execution.record(gpu_id, out, interval),
        ):
            info.update(
                status="running",
                gpu_wait_s=waited,
                started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            )
            save(out / "run.json", info)
            found = monitor(cmd, root, out, env, budget)
            info["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if script:
            if sha(script) != info["external_adapter_sha256"]:
                raise ValueError("External adapter changed during training")
            info["training_metrics"] = training_metrics(out, args.method)
    except BaseException:
        if (out / "gpu.csv").is_file():
            info["telemetry"] = execution.metrics(out / "gpu.csv")
        save(out / "run.json", info | {"status": "failed"})
        raise
    if interval is not None:
        info["telemetry"] = execution.metrics(out / "gpu.csv")
    info["status"] = "validating" if native_nabla else "completed"
    save(out / "run.json", info)
    return {"out": str(out), "checkpoints": len(found), "last_s": found[-1]["seconds"]}
