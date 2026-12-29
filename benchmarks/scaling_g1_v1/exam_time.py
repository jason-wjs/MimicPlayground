"""Measure time spent on whole-library checks in the paired MimicNow one-hour study."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.scaling_g1_v1 import long3600
from mimicplayground import data
from mimicplayground import mimicnow_clock as clock
from mimicplayground.compare import read
from mimicplayground.evaluate import save
from mimicplayground.train import training_metrics


def _clock(run, private):
    key, _, _, actor = long3600.checkpoint(run, private)
    method, _, seed, scope = key
    args = read(run / "weights/args.json")
    if (
        method != "mimicnow"
        or args.get("screen_evidence_every_s") != 60
        or args.get("certify_at_t1") != 1
        or args.get("log_every") != 50
    ):
        raise ValueError("Expected the same MimicNow examination and logging schedule")
    manifest = read(run / "training-archive.json")["files"]
    for name in ("weights/train_log.csv", "training-metrics.json"):
        path = run / name
        if path.is_symlink() or manifest.get(name) != {
            "bytes": path.stat().st_size,
            "sha256": data.sha(path),
        }:
            raise ValueError("Training metrics differ from the private archive")
    stats = training_metrics(run, method)
    if (
        stats != read(run / "training-metrics.json")
        or not 0 <= actor["updates"] - stats["last_logged_iteration"] < 50
    ):
        raise ValueError("Log or its final interval differs from the last checkpoint")
    timing = read(run / "weights/timing.json")
    start, shift, end = timing["t0_s"], timing["t1_s"], timing["process_to_checkpoint_s"]
    return {
        "training_set": scope,
        "seed": seed,
        **actor,
        "trainer_s": end,
        "t0_s": start,
        "t1_s": shift,
        "peak_allocated_bytes": timing["peak_torch_allocated_bytes"],
        "median_logged_iters_s": stats["median_iters_s"],
        "events": clock.events((run / "train.log").read_text(), start, shift, end),
    }


def generate(runs):
    private = {}
    rows = [_clock(run, private) for run in runs]
    seeds = sorted({r["seed"] for r in rows})
    if (
        not seeds
        or seeds != list(range(1, len(seeds) + 1))
        or len(rows) != len(private)
        or len(long3600.paired(private)) != len(seeds)
    ):
        raise ValueError("Expected exactly one training pair per MimicNow seed, starting at seed 1")
    return {
        "schema": clock.SCHEMA,
        "diagnostic_only": True,
        "method": "mimicnow",
        "budget_s": long3600.BUDGET,
        "rows": sorted(rows, key=lambda r: (r["seed"], r["training_set"])),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = generate(a.runs)
    save(a.out, result)
    print(f"Checked {len(result['rows'])} one-hour runs")


if __name__ == "__main__":
    main()
