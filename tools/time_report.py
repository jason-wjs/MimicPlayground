"""Time one paired report on private snapshots. Require byte equality on every public data file."""

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from mimicplayground.compare import read
from mimicplayground.data import sha
from mimicplayground.release_check import DOWNLOADS


def _rss(pid):
    """Sum process RSS on Linux. Shared pages can count more than once."""
    pending, seen = [pid], set()
    pages = 0
    while pending:
        item = pending.pop()
        if item in seen:
            continue
        seen.add(item)
        proc = Path("/proc") / str(item)
        try:
            pages += int((proc / "statm").read_text().split()[1])
            for path in (proc / "task").glob("*/children"):
                pending.extend(map(int, path.read_text().split()))
        except (FileNotFoundError, ProcessLookupError):
            # A process or thread can exit during the sample.
            continue
    return pages * os.sysconf("SC_PAGE_SIZE") / 2**20


def measured(command, target):
    """Exclude the independent byte comparison and benchmark wrapper from the timed region."""
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    start = time.monotonic()
    peak = 0.0
    with target.open("xb") as out, subprocess.Popen(command, stdout=out) as child:
        while child.poll() is None:
            peak = max(peak, _rss(child.pid))
            try:
                child.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                continue
    wall = time.monotonic() - start
    if child.returncode:
        raise subprocess.CalledProcessError(child.returncode, command)
    end = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = end.ru_utime + end.ru_stime - before.ru_utime - before.ru_stime
    return {"wall_s": wall, "cpu_s": cpu, "sampled_rss_mib": peak}


def benchmark(args):
    source = args.expect.with_suffix("")
    manifest = read(source / "dataset_manifest.json")
    if len(args.runs) != len(manifest["runs"]) or not (source / "conditions.json").is_file():
        raise ValueError("Expected a paired release and all of its runs in the original order")
    if args.final_readers < 0:
        raise ValueError("Use zero for the standard reader or a positive limit")
    command = [sys.executable, "-m", "mimicplayground.cli", "report", *args.runs, "--paired-conditions"]
    if manifest["baseline"]:
        command.extend(["--baseline", manifest["baseline"]])
    if args.final_readers:
        command.extend(["--final-readers", str(args.final_readers)])
    if args.latency_store:
        command.extend(["--latency-store", args.latency_store])
    for pair in args.latency_pair:
        command.extend(["--latency-pair", *pair])
    names = (*DOWNLOADS, "conditions.json")
    with TemporaryDirectory() as tmp:
        report = Path(tmp) / "report"
        output = report.with_suffix(".json")
        if manifest.get("quality_gates"):
            gates = Path(tmp) / "gates.json"
            gates.write_text(json.dumps(manifest["quality_gates"], allow_nan=False))
            command.extend(["--gates", gates])
        metrics = measured([*command, "--out", report], output)
        for expected, actual in [(args.expect, output), *((source / name, report / name) for name in names)]:
            if not actual.is_file() or actual.read_bytes() != expected.read_bytes():
                raise ValueError(f"Different rebuilt {expected.name}")
    return {
        "schema": "g1-report-timing-v1",
        **{k: manifest[k] for k in ("scope", "recipe", "clips")},
        "runs": len(args.runs),
        "final_readers": args.final_readers,
        "affinity_cpus": len(os.sched_getaffinity(0)),
        "matched_files": 1 + len(names),
        "manifest_sha256": sha(source / "dataset_manifest.json"),
        **metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--expect", required=True, type=Path)
    parser.add_argument("--final-readers", type=int, default=0, help="0 runs the original report path")
    parser.add_argument("--latency-store", type=Path)
    parser.add_argument("--latency-pair", nargs=2, action="append", type=Path, default=[])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = benchmark(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        print(json.dumps(result, allow_nan=False, indent=2), file=stream)


if __name__ == "__main__":
    main()
