"""Recompute a private run's timing and peak-memory summary without GPU access."""

import argparse
import json
import math
import re
from datetime import datetime
from pathlib import Path

from nabla_native import timeline

from mimicplayground import execution, nabla_audit, nabla_full
from mimicplayground.catalog import BONES, FULL
from mimicplayground.data import sha

SWAP = re.compile(r"update (\d+): working set (\d+) \((\d+) clips\) in (\d+(?:\.\d+)?) s")
ROTATIONS = {n + suffix for n in (nabla_full.RECIPE, nabla_full.CONTROL) for suffix in ("", "-probe")}


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def number(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("Expected a finite nonnegative measurement")
    return value


def timestamp(value):
    t = datetime.fromisoformat(value)
    if t.tzinfo is None:
        raise ValueError("Expected an absolute timestamp")
    return t.timestamp()


def host_usage(run, path, info):
    # Linux getrusage(RUSAGE_CHILDREN) reports the largest individual RSS.
    if path is None:
        return None
    usage = json.loads(path.read_text())
    launch = timestamp(usage["launch_utc"])
    finish = launch + number(usage["elapsed_s"])
    if (
        path.name != run.name + ".resources.json"
        or usage["exit_code"] != 0
        or launch > timestamp(info["started_utc"]) + 1
        or not 0 <= finish - timestamp(info["finished_utc"]) <= 300
    ):
        raise ValueError("Host usage record does not match this completed run")
    return number(usage["largest_child_peak_rss_kib"]) / 2**20


def device_memory(run, info, log):
    def gib(key):
        # Upstream rounds bytes / 1e9 to two decimals before logging.
        values = [number(row[key]) for row in samples if key in row]
        return round(max(values) * 1e9 / 2**30, 2) if values else None

    samples = [r["gpu_mem_gb"] for r in log if "gpu_mem_gb" in r]
    env = json.loads((run / "environment.json").read_text())["variables"]
    allocator = env.get("XLA_PYTHON_CLIENT_ALLOCATOR")
    if allocator not in (None, "bfc", "cuda_async", "default", "platform"):
        raise ValueError("Unknown JAX allocator")
    interval = info.get("gpu_sample_interval_s")
    telemetry = {}
    if interval is not None:
        telemetry = execution.metrics(run / "gpu.csv")
        if type(interval) is not int or not 1 <= interval <= 60 or telemetry != info["telemetry"]:
            raise ValueError("Device telemetry differs from the training record")
    elif info.get("telemetry") is not None or (run / "gpu.csv").exists():
        raise ValueError("Device samples lack a sampling interval")
    return {
        "jax_allocator": allocator,
        "jax_memory_records": len(samples),
        "jax_logged_peak_live_gib": gib("peak_bytes_in_use"),
        "jax_sampled_pool_peak_gib": gib("pool_bytes"),
        # The common recorder samples a physical card, without PID attribution.
        "gpu_process_sampled_peak_mib": None,
        "gpu_device_sampled_peak_mib": telemetry.get("peak_sampled_mib"),
        "gpu_device_mean_utilization_pct": telemetry.get("utilization_mean_pct"),
        "gpu_device_sample_interval_s": interval,
        "gpu_device_samples": telemetry.get("samples", 0),
        "gpu_device_invalid_samples": telemetry.get("invalid_samples", 0),
    }


def exchanges(run, period, last_update):
    sets = rows(run / "weights/working_sets.jsonl")
    waits = [number(r["wait_s"]) for r in sets[1:]]
    durations = []
    with (run / "train.log").open() as stream:
        for line in stream:
            if not line.startswith("update ") or ": working set " not in line:
                continue
            match = SWAP.fullmatch(line.strip())
            i = len(durations) + 1
            if not match or i >= len(sets):
                raise ValueError("Unexpected exchange record")
            expected = (period * i, i, sum(sets[i]["shards"].values()))
            if tuple(map(int, match.groups()[:3])) != expected:
                raise ValueError("Incorrect exchange number, update or clip count")
            durations.append(number(float(match[4])))
    # A deadline can stop the trainer between receiving and installing a set.
    if len(waits) - len(durations) not in (0, 1) or len(durations) < last_update // period:
        raise ValueError("Missing completed exchange")
    return {
        "exchanges_completed": len(durations),
        "exchanges_rounded_total_s": round(math.fsum(durations), 1),
        "prefetch_wait_after_initial_total_s": math.fsum(waits),
        "prefetch_wait_after_initial_max_s": max(waits, default=None),
    }


def saves(run, info, records, log):
    w = run / "weights"
    last_update = 0
    previous = 0
    for record in records:
        match = re.fullmatch(r"ckpt_(\d{6})\.npz", record["file"])
        if not match or int(match[1]) <= last_update or number(record["seconds"]) <= previous:
            raise ValueError("Invalid observer checkpoint")
        # The fast-rotation audit already checks every actor digest.
        if info["recipe"] not in ROTATIONS and sha(w / record["file"]) != record["sha256"]:
            raise ValueError("Changed observer checkpoint")
        last_update = int(match[1])
        previous = record["seconds"]
    if not last_update or (info["recipe"] != "native6h" and previous > info["budget_s"]):
        raise ValueError("Expected a save within the observer budget")
    clocks = w / "checkpoint_clocks.jsonl"
    overhead = None
    trainer = None
    if clocks.is_file():
        # A final write may have missed the observer's external cutoff.
        stamps = rows(clocks)
        paired = timeline(records, stamps[: len(records)])
        overhead = records[0]["seconds"] - stamps[0]["trainer_s"]
        trainer = paired["checkpoints"][-1]["trainer_s"]
        if info["recipe"] == "native6h":
            path = run / "native_timeline.json"
            if sha(path) != info["native_timeline_sha256"] or paired != json.loads(path.read_text()):
                raise ValueError("Native checkpoint timeline changed")
    elif info["recipe"] == "native6h" or info["recipe"] in ROTATIONS:
        raise ValueError("Missing trainer clocks")
    for i, row in enumerate(log):
        if row["iter"] != i * 10 or number(row["wall_s"]) <= (log[i - 1]["wall_s"] if i else 0):
            raise ValueError("Invalid update or training time")
    elapsed = timestamp(info["finished_utc"]) - timestamp(info["started_utc"])
    if max(previous, log[-1]["wall_s"]) > elapsed + 1:
        raise ValueError("Training or observer time exceeds the process interval")
    return {
        "first_save_observer_minus_trainer_s": overhead,
        "last_save_update": last_update,
        "last_save_observer_s": previous,
        "last_save_trainer_s": trainer,
        "last_save_updates_per_observer_s": last_update / previous,
        "logged_updates_per_trainer_s": (log[-1]["iter"] + 1) / log[-1]["wall_s"],
    }


def report(run, *, host=None):
    info = json.loads((run / "run.json").read_text())
    weights = run / "weights"
    cfg = json.loads((weights / "config.json").read_text())
    recipe = info["recipe"]
    full = recipe in (nabla_full.RECIPE, nabla_full.RECIPE + "-probe")
    data = FULL if full else BONES
    if (
        info["method"] != "nablamimic"
        or info["status"] != "completed"
        or info["scope"] != data.scope
        or info["protocol"] != data.protocol
        or recipe not in ROTATIONS | {"native6h", "official", "budget30"}
        or info["commit"] != nabla_full.REVISION
        or info["budget_s"] != (21600 if recipe == "native6h" else 1800)
        or (recipe in ROTATIONS | {"native6h"} and info.get("timing_eligible") is not False)
        or cfg["git_commit"] != info["commit"]
        or cfg["git_dirty"] is not False
        or type(info["seed"]) is not int
        or info["seed"] != cfg["seed"]
    ):
        raise ValueError("Expected a completed run of the pinned NablaMimic trainer")
    if recipe in ROTATIONS:
        stats = nabla_full.audit(run, info["seed"], recipe.endswith("-probe"), bones_control=not full)
    else:
        expected = (8, 320, 64) if recipe == "budget30" else (8, 2000, 250)
        if (cfg["ws_shards"], cfg["ws_swap"], cfg["ckpt_every"]) != expected:
            raise ValueError("Unexpected BONES rotation or checkpoint interval")
        stats = nabla_audit.training_metrics(run)
    if any(stats.get(k) != v for k, v in info.get("training_metrics", {}).items()):
        raise ValueError("Training metrics changed")
    log = rows(weights / "log.jsonl")
    records = json.loads((run / "checkpoints.json").read_text())
    timing = saves(run, info, records, log)
    return {
        "recipe": recipe,
        "seed": info["seed"],
        **timing,
        **exchanges(run, cfg["ws_swap"], max(timing["last_save_update"], log[-1]["iter"])),
        **device_memory(run, info, log),
        "host_largest_child_peak_rss_gib": host_usage(run, host, info),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--host-usage", type=Path, help="Matching Linux child usage record")
    args = parser.parse_args()
    print(json.dumps(report(args.run, host=args.host_usage), indent=2, allow_nan=False))
