"""Paired-304K training with the S0 Stage 1 preset and a checked, read-only cache."""

import argparse
import json
import os
import re
import runpy
import subprocess
import sys
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from . import execution
from .data import sha
from .evaluate import save
from .paired import COUNTS, TRAIN_SHA
from .paired_cache import verify_generation
from .paired_verify import manifest
from .robots import robot
from .train import environment, monitor, training_metrics

COUNT = sum(COUNTS.values())
ENGINE = (
    "s0_train/curricula/presets.py",
    "s0_train/interfaces/base.py",
    "s0_train/interfaces/sparse5.py",
    "s0_train/engines/partymimic/train.py",
    "s0_train/engines/partymimic/motion.py",
    "s0_assets/registry.py",
)


def sources(s0):
    files = set(ENGINE)
    files.update(p.relative_to(s0).as_posix() for p in (s0 / "s0_train/engines/partymimic").glob("*.py"))
    return {name: sha(s0 / name) for name in sorted(files)}


def check_sources(s0, expected):
    if sources(s0) != expected:
        raise ValueError("S0 source files changed after preflight")


def read(path):
    with path.open() as f:
        return json.load(f)


def preflight(work, r, s0):
    """Verify the complete cache before taking the device lock."""
    rows, checksum = manifest(work / "paired", r, "train")
    proof = read(work / f"{r.alias}-verified/verification.json")
    cache = work / f"{r.alias}-cache"
    candidates = list(cache.glob("*/meta.json"))
    if len(candidates) != 1:
        raise ValueError("Expected one published S0 cache generation")
    generation = candidates[0].parent
    meta = read(candidates[0])
    if (
        proof["protocol"] != r.protocol
        or proof["overlap"]
        or proof["train"]["manifest"] != checksum
        or proof["train"]["spec"] != r.spec_sha256
        or proof["train"]["resampler"] != sha(s0 / "s0_train/engines/partymimic/motion.py")
        or meta["version"] != 2
        or generation.name != meta["fingerprint"][:16]
        or meta["num_joints"] != len(r.joints)
        or meta["num_frames"] != proof["packed_frames"]
        or len(rows) != COUNT
        or proof["train_clips"] != len(rows)
    ):
        raise ValueError("Paired data, S0 version or robot mismatch")
    for row, name, n, source in zip(rows, meta["names"], meta["lens"], meta["subsets"], strict=True):
        if (
            name != (row.get("name") or Path(row["path"]).stem)
            or row["subset"] != source
            or row["format"] != "roto_npz"
            or row.get("weight", 1) != 1
            or row.get("sha256")
            or n != int(((row["frames"] - 1) / row["fps"]) / 0.02) + 1
        ):
            raise ValueError("S0 clip identity, length or sampling weight changed")
    if sum(meta["lens"]) != meta["num_frames"]:
        raise ValueError("Cache boundaries do not cover all frames")
    audit = verify_generation(generation, meta)
    if (
        audit["protocol"] != r.protocol
        or audit["source_sha256"] != proof["training_files_sha256"]
        or audit["train"] != proof["train"]
        or audit["num_frames"] != meta["num_frames"]
        or audit["num_clips"] != len(rows)
    ):
        raise ValueError("Cache is not bound to the verified training sources")
    return audit


def bind(motion, rows, r, generation):
    """Use only the preflighted arrays. Never fetch or rebuild from mutable source files."""
    meta = read(generation / "meta.json")
    if motion.CACHE_VERSION != 2 or motion.CONTROL_DT != 0.02:
        raise ValueError("Unsupported S0 motion cache or control rate")
    paths = [row["path"] for row in rows]

    def key(files, formats, robot_name, joint_names, file_hashes=None):
        if (
            list(files) != paths
            or list(formats) != ["roto_npz"] * len(paths)
            or robot_name != r.name
            or tuple(joint_names) != r.joints
            or (file_hashes is not None and list(file_hashes) != [None] * len(paths))
        ):
            raise ValueError("S0 resolved a different selection")
        return meta["fingerprint"]

    def refuse(*args, **kwargs):
        raise RuntimeError("S0 could not load the preflighted Paired cache")

    original = motion.MotionLib.from_manifest

    def checked(*args, **kwargs):
        lib = original(*args, **kwargs)
        if (
            lib.cache_gen_dir != generation
            or not lib.compact
            or not lib.lazy_fk
            or lib.num_frames != meta["num_frames"]
            or list(lib.names) != meta["names"]
        ):
            raise ValueError("S0 consumed an unexpected cache or training layout")
        return lib

    motion._cache_fingerprint = key
    motion._stream_build_cache = motion._load_in_memory_to_device = refuse
    motion.MotionLib.from_manifest = staticmethod(checked)


def check_recipe(argv, name, updates, seed):
    options = [arg.split("=", 1)[0] for arg in argv if arg.startswith("--")]
    for flag, value in {
        "--robot": name,
        "--iterations": updates,
        "--seed": seed,
        "--interface": "sparse5",
    }.items():
        if (
            options.count(flag) != 1
            or flag not in argv
            or argv[argv.index(flag) + 1 : argv.index(flag) + 2] != [str(value)]
        ):
            raise ValueError(f"Unexpected S0 flag {flag}")
    if {"--init", "--resume", "--pipeline"} & set(options):
        raise ValueError("Expected from-scratch, single GPU Stage 1")


def simulation_capacity(r):
    """Retain each robot's contact allocation and use the same constraint capacity."""
    original, contacts = {"g1": (500, 128), "h2": (500, 160), "a3": (600, 192)}[r.alias]
    return {"upstream_njmax": original, "njmax": 1536, "nconmax": contacts}


def capacity_line(r):
    return "mplay simulation " + r.name + " " + json.dumps(simulation_capacity(r), sort_keys=True)


def bind_simulation(env, r):
    """Wrap only the S0 scene constructor in the training subprocess."""
    original = env.make_sim
    limits = simulation_capacity(r)

    def make_sim(spec):
        if spec.name != r.name:
            raise ValueError("Unexpected robot at S0 simulator construction")
        cfg = original(spec)
        if cfg.njmax != limits["upstream_njmax"] or cfg.nconmax != limits["nconmax"]:
            raise ValueError("S0 simulator capacity differs from the pinned robot configuration")
        cfg = replace(cfg, njmax=limits["njmax"])
        print(capacity_line(r), flush=True)
        return cfg

    env.make_sim = make_sim


def validate(out, found, updates, frames):
    info = read(out / "run.json")
    r = robot(info["robot"])
    log = (out / "train.log").read_text()
    if re.search(r"\boverflow\s*-\s*please increase\b", log, re.IGNORECASE):
        raise ValueError("MuJoCo Warp overflow during training")
    markers = [line for line in log.splitlines() if line.startswith("mplay simulation ")]
    if info.get("simulation_capacity") != simulation_capacity(r) or markers != [capacity_line(r)]:
        raise ValueError("Missing or inconsistent simulator capacity evidence")
    token = f"motion: {COUNT} clips, {frames} frames, compact=True, lazy_fk=True,"
    if (
        token not in log
        or found[-1]["file"] != f"ckpt_{updates:06}.pt"
        or not (out / "weights/last.pt").is_file()
    ):
        raise ValueError("Incomplete stage or incorrect motion count and storage")
    stats = training_metrics(out, "partymimic")
    if stats["last_logged_iteration"] != updates:
        raise ValueError("The final update is missing from the S0 log")
    return stats


def engine(run, *, dry_run=False):
    """Execute in S0's own interpreter, leaving repository files unmodified."""
    info = read(run / "run.json")
    check_sources(Path.cwd(), info["engine_sha256"])
    if info["adapter_sha256"] != sha(__file__):
        raise ValueError("Paired training adapter changed after preflight")
    from s0_train.curricula.presets import build_train_argv
    from s0_train.engines.partymimic import env, motion

    work, r = Path(info["work"]), robot(info["robot"])
    if info.get("simulation_capacity") != simulation_capacity(r):
        raise ValueError("Simulation capacity changed after preflight")
    bind_simulation(env, r)
    rows, checksum = manifest(work / "paired", r, "train")
    cache = work / f"{r.alias}-cache"
    generation = cache / info["fingerprint"][:16]
    if (
        sha(motion.__file__) != info["resampler_sha256"]
        or sha(generation / "meta.json") != info["meta_sha256"]
        or sha(generation / "audit.json") != info["audit_sha256"]
        or checksum != info["manifest_sha256"]
    ):
        raise ValueError("S0 engine or checked cache metadata changed after preflight")
    for file, stamp in info["cache_files"].items():
        st = (generation / file).stat()
        if [st.st_size, st.st_mtime_ns, st.st_ino] != stamp:
            raise ValueError("Cache array changed after preflight")
    bind(motion, rows, r, generation)
    argv = build_train_argv(
        robot=r.name,
        interface="sparse5",
        stage=1,
        motion_dir=info["data_root"],
        log_dir=str(run / "weights"),
        seed=info["seed"],
        iterations=info["updates"],
        debug=info["debug"],
        extra_args=[
            "--motion_manifest",
            str(work / "paired" / r.alias / "train.json"),
            "--motion_cache",
            str(cache),
        ],
    )
    check_recipe(argv, r.name, info["updates"], info["seed"])
    save(run / "recipe.json", argv)
    if dry_run:
        from s0_train.engines.partymimic.robot import get_robot

        env.make_sim(get_robot(r.name))
        resolved = motion.parse_manifest(
            work / "paired" / r.alias / "train.json", split="train", data_root=info["data_root"]
        )
        key = motion._cache_fingerprint(
            [row["path"] for row in resolved],
            [row["format"] for row in resolved],
            r.name,
            r.joints,
            file_hashes=[row.get("sha256") for row in resolved],
        )
        if key != info["fingerprint"] or motion._resolve_existing_cache_gen(cache, key)[0] != generation:
            raise ValueError("S0 generation lookup mismatch")
        print(json.dumps({"clips": len(rows), "fingerprint": key, "updates": info["updates"]}))
        return
    sys.argv = ["s0_train.engines.partymimic.train", *argv]
    runpy.run_module("s0_train.engines.partymimic.train", run_name="__main__")


def run(a):
    if a.seed < 0 or a.duration < 60:
        raise ValueError("Expected a nonnegative seed and a training window of at least 60 s")
    work, s0, out, r = a.work.resolve(), a.s0.resolve(), a.out.resolve(), robot(a.robot)
    r.verify(s0 / "s0_assets")
    audit = preflight(work, r, s0)
    folder = work / f"{r.alias}-cache" / audit["fingerprint"][:16]
    data_root = read(work / "paired" / r.alias / "train.json")["data_root"]
    env = os.environ.copy()
    py = str((a.python or s0 / ".venv/bin/python").absolute())
    command = [py, "-u", "-m", "mimicplayground.paired_train", "--engine", str(out)]
    env.update(
        PM_COMPACT_MOTION="1",
        PM_LAZY_FK="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=os.pathsep.join([str(s0), str(Path(__file__).resolve().parents[1])]),
    )
    if "PYTORCH_CUDA_ALLOC_CONF" not in env:
        env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    version = sources(s0)
    files = {}
    for name in audit["sha256"]:
        path = folder / f"{name}.f32"
        st = path.stat()
        files[path.name] = [st.st_size, st.st_mtime_ns, st.st_ino]
    info = {
        "method": "s0-partymimic",
        "scope": "paired304k",
        "robot": r.name,
        "protocol": r.protocol,
        "recipe": "stage1-debug" if a.debug else "stage1",
        "debug": a.debug,
        "updates": 80 if a.debug else 12000,
        "timing_eligible": False,
        "budget_s": a.duration,
        "work": str(work),
        "data_root": data_root,
        "seed": a.seed,
        "source_sha256": TRAIN_SHA,
        "manifest_sha256": audit["train"]["manifest"],
        "resampler_sha256": audit["train"]["resampler"],
        "spec_sha256": r.spec_sha256,
        "simulation_capacity": simulation_capacity(r),
        "fingerprint": audit["fingerprint"],
        "num_frames": audit["num_frames"],
        "meta_sha256": sha(folder / "meta.json"),
        "audit_sha256": sha(folder / "audit.json"),
        "cache_files": files,
        "engine_sha256": version,
        "torch_allocator": env.get("PYTORCH_ALLOC_CONF", env.get("PYTORCH_CUDA_ALLOC_CONF")),
        "adapter_sha256": sha(__file__),
        "command": command,
        "status": "ready",
    }
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    if a.dry_run:
        info.update(status="dry-run")
        save(out / "run.json", info)
        subprocess.run(command + ["--dry-run"], env=env | {"CUDA_VISIBLE_DEVICES": ""}, cwd=s0, check=True)
        return
    device = env["CUDA_VISIBLE_DEVICES"]
    if not device or "," in device or not a.gpu_lock or not a.release_by:
        raise ValueError("Expose a single GPU and specify its lock and release time")
    gpu = subprocess.check_output(
        ["nvidia-smi", "-i", device, "--query-gpu=name,memory.total,uuid", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    if "H100" not in gpu or not 78000 <= int(gpu.split(",")[1]) <= 84000:
        raise ValueError("Expected an H100 80 GB")
    interval = a.sample_gpu or 3
    save(out / "environment.json", environment(py, env))
    info.update(gpu=gpu, gpu_sample_interval_s=interval, release_by=a.release_by)
    save(out / "run.json", info)
    try:
        with (
            execution.reserve(
                device, a.duration, lock=a.gpu_lock, wait=a.wait_seconds, deadline=a.release_by
            ) as waited,
            execution.record(device, out, interval),
        ):
            info.update(status="running", started_utc=datetime.now(UTC).isoformat(), gpu_wait_s=waited)
            save(out / "run.json", info)
            started = time.monotonic()
            found = monitor(command, s0, out, env, a.duration)
            info.update(observer_s=time.monotonic() - started, finished_utc=datetime.now(UTC).isoformat())
        info.update(training_metrics=validate(out, found, info["updates"], info["num_frames"]))
        info.update(status="completed", telemetry=execution.metrics(out / "gpu.csv"))
    except BaseException:
        save(out / "run.json", info | {"status": "failed"})
        raise
    save(out / "run.json", info)
    print(
        json.dumps({"checkpoint": found[-1], "gpu": info["telemetry"], "training": info["training_metrics"]})
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true")
    if "--engine" in sys.argv:
        p.add_argument("--engine", type=Path, required=True)
        a = p.parse_args()
        engine(a.engine, dry_run=a.dry_run)
        return
    for key in ("work", "s0", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--robot", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--duration", type=int, default=5400)
    p.add_argument("--debug", action="store_true")
    p.add_argument("--python", type=Path)
    execution.configure(p)
    run(p.parse_args())


if __name__ == "__main__":
    main()
