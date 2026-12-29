"""Turn one trusted training run into the evidence needed by the normal report."""

import os
from pathlib import Path

from . import adapter, replay_queue
from .boards import coverage
from .compare import read
from .data import sha
from .train import training_metrics


def configure(sub, default_xml):
    c = sub.add_parser(
        "benchmark", help="Export a completed run, measure latency, replay the library and build a report"
    )
    replay_queue.configure_inputs(c, default_xml)
    replay_queue.configure_resources(c)
    c.add_argument("--out", type=Path, help="Fresh aggregate report directory, required with --store")
    c.add_argument("--gates", type=Path, help="Also evaluate checkpoint quality limits")


def score(args):
    info = read(args.run / "run.json")
    if info["status"] != "completed" or (info["scope"] == "smoke") != args.smoke:
        raise ValueError("Expected completed training with matching scope")
    script = adapter.resolve(info["method"], args.adapter)
    if script and sha(script) != info["external_adapter_sha256"]:
        raise ValueError("Expected the same trusted adapter used for training")

    if args.smoke:
        timing = (args.latency_cpu, args.latency_lock_dir, args.max_other_cpu_pct, args.max_off_cpu_pct)
        if args.out or args.reuse_nominal or any(t is not None for t in timing):
            raise ValueError("The smoke check has no publication, nominal reuse or latency stage")
        stages = ("final",)
    else:
        if not args.out or args.out.exists() or args.out.is_symlink():
            raise ValueError("Use a fresh --out report directory")
        if args.latency_cpu not in os.sched_getaffinity(0) or not args.latency_lock_dir:
            raise ValueError("Choose an available --latency-cpu and a shared --latency-lock-dir")
        # Reject ineligible runs, damaged weights and logs before committing hours to simulation.
        coverage(args.run)
        training_metrics(args.run, info["method"])
        stages = ("latency", "final")

    replay_queue.run_stages(args, stages)
