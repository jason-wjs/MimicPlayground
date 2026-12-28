"""Study faster working-set rotation on Full-323K outside the fixed-budget leaderboard."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from mimicplayground import execution, full, nabla, train
from mimicplayground import nabla_full as study
from mimicplayground.catalog import FULL
from mimicplayground.data import sha
from mimicplayground.evaluate import save, selection
from mimicplayground.score import verified_policy

BRIDGE = Path(__file__).resolve().with_name("nabla_train.py")


def command(args):
    cmd = [
        str(args.python.absolute()),
        "-u",
        str(BRIDGE),
        "--config",
        str(args.repo.resolve() / "configs/bones.args"),
        "--motion-lib",
        str(args.cache.resolve()),
        "--seed",
        str(args.seed),
        "--out",
        str(args.out.resolve() / "weights"),
        "--ws-shards",
        str(study.WIDTH),
        "--ws-swap",
        str(study.PERIOD),
        "--ckpt-every",
        str(study.PERIOD),
    ]
    if args.probe:
        cmd.extend(["--iters", str(study.PROBE_UPDATES)])
    return cmd


def preflight(args):
    study.scene(args.repo)
    if not 0 <= args.seed < 2**32:
        raise ValueError("Provide a valid NumPy seed")
    if not (args.store / "evaluation.npz").is_file():
        raise ValueError("Prepare the Full-323K evaluation fixture first")
    meta, _ = full.library(args.store)
    summary = study.plan(meta["motions"])
    digest = study.validate_cache(meta["motions"], args.cache, args.workers)
    return {
        "method": "nablamimic",
        "scope": FULL.scope,
        "protocol": FULL.protocol,
        "revision": FULL.revision,
        "states": full.STATES_SHA,
        "index_sha256": full.INDEX_SHA,
        "names_sha256": full.NAMES_SHA,
        "fixture_sha256": full.FIXTURE_SHA,
        "timing_eligible": False,
        "recipe": study.RECIPE + ("-probe" if args.probe else ""),
        "seed": args.seed,
        "commit": study.REVISION,
        "budget_s": study.BUDGET,
        "working_set_plan": summary,
        "command": command(args),
        "adapter_sha256": sha(__file__),
        "observer_sha256": sha(train.__file__),
        "execution_sha256": sha(execution.__file__),
        "nabla_full_sha256": sha(study.__file__),
        "nabla_adapter_sha256": sha(nabla.__file__),
        "nabla_train_sha256": sha(BRIDGE),
        "nabla_cache_sha256": digest,
        "gpu_sample_interval_s": args.sample_gpu,
        "release_by": args.release_by,
    }


def run(args):
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    env = train.process_environment("nablamimic")
    device = env["CUDA_VISIBLE_DEVICES"]
    if not device or "," in device:
        raise ValueError("Expose exactly one GPU")
    gpu = subprocess.check_output(
        ["nvidia-smi", "-i", device, "--query-gpu=name,memory.total,uuid", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    if "H100" not in gpu or not 78000 <= int(gpu.split(",")[1]) <= 84000:
        raise ValueError("Expected one H100 80 GB")
    info = preflight(args) | {"gpu": gpu, "status": "ready"}
    out.mkdir(parents=True)
    save(out / "environment.json", train.environment(info["command"][0], env))
    manifest = out / "run.json"
    save(manifest, info)
    try:
        with (
            execution.reserve(
                device,
                study.BUDGET,
                lock=args.gpu_lock,
                wait=args.wait_seconds,
                deadline=args.release_by,
            ) as waited,
            execution.record(device, out, args.sample_gpu),
        ):
            info.update(
                status="running",
                gpu_wait_s=waited,
                started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            )
            save(manifest, info)
            records = train.monitor(info["command"], args.repo.resolve(), out, env, study.BUDGET)
            info.update(status="validating", finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        if args.sample_gpu is not None:
            info["telemetry"] = execution.metrics(out / "gpu.csv")
        save(manifest, info)
        info["training_metrics"] = study.audit(out, args.seed, args.probe)
        if sha(args.cache / "index.json") != info["nabla_cache_sha256"]:
            raise ValueError("Full-323K cache manifest changed during training")
        save(manifest, info | {"status": "completed"})
    except BaseException:
        save(manifest, info | {"status": "failed"})
        raise
    return {"checkpoints": len(records), "last_s": records[-1]["seconds"], **info["training_metrics"]}


def capture(args):
    """Capture the final actor's eight real histories from this store's own quick split."""
    from nabla_capture import capture as histories

    from mimicplayground import sim

    info = json.loads((args.run / "run.json").read_text())
    if (
        info["status"] != "completed"
        or info["method"] != "nablamimic"
        or info["scope"] != FULL.scope
        or info.get("timing_eligible") is not False
        or info["recipe"] not in (study.RECIPE, study.RECIPE + "-probe")
    ):
        raise ValueError("Expected a completed Full-323K NablaMimic study or probe")
    record = json.loads((args.run / "checkpoints.json").read_text())[-1]
    if sha(args.run / "weights" / record["file"]) != record["sha256"]:
        raise ValueError("Last actor changed")
    policy = verified_policy(args.run / "eval" / record["file"], record, info)
    identity, clips = selection(args.store, "quick", False)
    keys = ("protocol", "revision", "states", "index_sha256", "names_sha256", "fixture_sha256")
    if identity["protocol"] != FULL.protocol or any(identity[k] != info[k] for k in keys):
        raise ValueError("Full-323K replay store differs from training")
    states = np.load(args.store / "states.npy", mmap_mode="r", allow_pickle=False)
    samples = histories(sim.build_model(args.xml), sim.Policy(policy), states, clips)
    with open(args.out, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)) as f:
        np.savez(f, **samples)
    return {
        "checkpoint_sha256": record["sha256"],
        "policy_sha256": sha(policy),
        "xml_sha256": sha(args.xml),
        "probe_sha256": sha(args.out),
        "quick_ids_sha256": identity["ids_sha256"],
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    estimate = actions.add_parser("plan", help="Read verified metadata and estimate padded capacity")
    prepare = actions.add_parser("cache", help="Build all uncompressed Full-323K reference shards on CPU")
    training = actions.add_parser("train", help="Observe a fresh research run or exchange probe")
    probes = actions.add_parser("capture", help="Collect private action probes from Full-323K quick replays")
    for p in (estimate, prepare, training, probes):
        p.add_argument("--store", type=Path, required=True)
    for p in (prepare, training):
        p.add_argument("--repo", type=Path, default=Path("external/NablaMimic"))
        p.add_argument("--cache", type=Path, required=True)
        p.add_argument("--workers", type=int, default=4)
    training.add_argument("--python", type=Path, required=True)
    training.add_argument("--out", type=Path, required=True)
    training.add_argument("--seed", type=int, default=0)
    training.add_argument("--probe", action="store_true", help="Stop after 352 updates and five swaps")
    probes.add_argument("--run", type=Path, required=True)
    probes.add_argument("--out", type=Path, required=True)
    probes.add_argument(
        "--xml", type=Path, default=Path("external/MimicNow/data/g1_description/g1_29dof.xml")
    )
    execution.configure(training)
    args = parser.parse_args()
    if args.action == "train":
        result = run(args)
    elif args.action == "capture":
        result = capture(args)
    elif args.action == "cache":
        result = study.prepare(args.store.resolve(), args.repo.resolve(), args.cache.resolve(), args.workers)
    else:
        result = study.plan(full.library(args.store, verify=False)[0]["motions"])
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
