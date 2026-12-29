"""Summarize repeated XMimic comparisons as medians of within-seed changes."""

import argparse
import re
from pathlib import Path
from statistics import median

from .compare import IDENTITY, read
from .evaluate import save
from .research_pair import evidence, paired_trial


def _device(text):
    match = re.fullmatch(
        r"(NVIDIA H100 (?:80GB HBM3|PCIe)),\s*(\d+),\s*GPU-([0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12})",
        text,
    )
    if not match or not 78000 <= int(match[2]) <= 84000:
        raise ValueError("Expected a recorded H100 80 GB device")
    return (match[1], int(match[2])), match[3].lower()


def settings(path, trial, devices=None):
    _, run, args, _ = evidence(path)
    args.pop("seed")
    replay = read(path / "summary.json")
    device = run["gpu"]
    if devices is not None:
        device, unit = _device(device)
        devices.add(unit)
    return (
        run["commit"],
        device,
        run.get("overrides", {}),
        args,
        trial["change"],
        trial["updates"],
        trial["motion_set_sha256"],
        set(trial["profiles"]),
        tuple(replay.get(k) for k in (*IDENTITY, "scope", "split", "ids_sha256")),
    )


def summarize(rows):
    """Only report a median when every replicate has a paired observation."""
    metrics = set.intersection(*(set(row["delta"]) for row in rows))
    result = {
        "common_success": [row["common_success"] for row in rows],
        "failed_delta": [row["failed_delta"] for row in rows],
        "median_delta": {k: median(row["delta"][k] for row in rows) for k in sorted(metrics)},
    }
    if all("delta" in row.get("excess_mpjpe_mm", {}) for row in rows):
        result["median_delta"]["excess_mpjpe_mm"] = median(row["excess_mpjpe_mm"]["delta"] for row in rows)
    return result


def paired_cohort(pairs, *, device_per_seed=False):
    trials = []
    devices = set() if device_per_seed else None
    expected = None
    for before, after in pairs:
        trial = paired_trial(before, after)
        current = settings(before, trial, devices)
        if expected is not None and current != expected:
            raise ValueError("Training settings, intervention or replay selection differ between seeds")
        trials.append(trial)
        expected = current
    trials.sort(key=lambda row: row["seed"])
    seeds = [row["seed"] for row in trials]
    if len(trials) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("A cohort requires at least two pairs with distinct seeds")
    first = trials[0]
    result = {
        "seeds": seeds,
        "change": first["change"],
        "updates": first["updates"],
        "summary": {name: summarize([row["profiles"][name] for row in trials]) for name in first["profiles"]},
        "trials": trials,
    }
    if devices:
        model, memory = expected[1]
        result["device_matching"] = {
            "within_seed": True,
            "gpu_model": model,
            "memory_mib": memory,
            "devices": len(devices),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, action="append", type=Path, required=True, metavar=("BASE", "NEW"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--device-per-seed", action="store_true", help="Match physical H100s within each seed"
    )
    args = parser.parse_args()
    result = paired_cohort(args.pair, device_per_seed=args.device_per_seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, result)


if __name__ == "__main__":
    main()
