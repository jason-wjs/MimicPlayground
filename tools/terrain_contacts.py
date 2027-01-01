"""Post hoc check of one scoring gate on unchanged, audited 30-minute trajectories."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from mimicplayground.compare import read
from mimicplayground.terrain import freeze, queue, release, replay
from mimicplayground.terrain.metrics import score
from mimicplayground.terrain.scenes import SCENES


def body_only(row, packet):
    # Stops outrank body contact. Only a full-length trial with this primary
    # failure can turn into a pass by ignoring non-sole contact alone.
    if row["reason"] != "body_contact":
        return False
    trial = packet[: row["steps"]].copy()
    trial["body_force"] = 0
    return score(trial, SCENES[row["scene"]], row["steps"])["passed"]


def table(panel, counts):
    rows = []
    for method in panel["methods"]:
        for key in ("core", *SCENES):
            cell = panel["cells"][key]
            row = cell["methods"][method]
            primary = row["failures"].get("body_contact", 0)
            only = sum(counts[method, k] for k in cell["scenes"])
            relaxed = row["passed"] + only
            if not (0 <= only <= primary and relaxed <= row["stable"]):
                raise ValueError("Inconsistent body contacts or stable finish counts")
            rows.append(
                {
                    "method": method,
                    "scene": key,
                    "trials": row["n"],
                    "survived": row["survived"],
                    "passed": row["passed"],
                    "body_primary": primary,
                    "body_only": only,
                    "pass_without_body_gate": relaxed,
                }
            )
    return rows


def measure(bundle, sweep, study, release_trace_cache=False):
    data = read(study / "summary.json")
    release.check(data)
    spec = freeze.load(bundle)
    panel = data["panels"]["1800"]
    if data["seeds"] != [1, 2, 3] or data["manifest_sha256"] != spec["manifest_sha256"]:
        raise ValueError("Expected the three-seed study and its original motion selection")
    counts = Counter()
    for policy in panel["policies"]:
        folder = sweep / queue.label(policy)
        result, rows = replay.audit(bundle, spec, folder)
        evidence = result["inputs"]["policy"]
        if (
            evidence["cutoff_s"] != 1800
            or any(policy[k] != evidence[k] for k in ("method", "seed", "policy_sha256"))
            or any(policy[k] != result[k] for k in ("trace_sha256", "trials_sha256"))
        ):
            raise ValueError("Private replay does not match the 30-minute aggregate")
        traces = np.load(folder / "trace.npy", mmap_mode="r", allow_pickle=False)
        for row, packet in zip(rows, traces.reshape(-1, traces.shape[-1]), strict=True):
            if body_only(row, packet):
                counts[policy["method"], row["scene"]] += 1
        del packet, traces
        if release_trace_cache:
            queue.release_cache(folder)
    return table(panel, counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "sweep", "study", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--release-trace-cache", action="store_true")
    args = p.parse_args()
    results = measure(args.bundle, args.sweep, args.study, args.release_trace_cache)
    with args.out.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
