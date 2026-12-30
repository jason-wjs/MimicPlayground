"""Paired MJWarp diagnostics for one ONNX model. Never merge backend leaderboards."""

import argparse
from pathlib import Path

import numpy as np

from .compare import checked_rows, paired, read, replay
from .data import sha
from .evaluate import save


def check_inputs(reference, gpu):
    selection = reference["selection"] if reference.get("scope") == "diagnostic" else reference
    for key in ("scope", "protocol", "revision", "split", "states", "fixture_sha256", "ids_sha256", "init"):
        if not selection.get(key) or selection[key] != gpu["selection"].get(key):
            raise ValueError(f"Mismatched {key}")
    for key in ("index_sha256", "names_sha256"):
        if selection.get(key) != gpu["selection"].get(key):
            raise ValueError(f"Mismatched {key}")
    for key in ("policy_sha256", "xml_sha256", "check_sha256", "ort"):
        if not reference.get(key) or reference[key] != gpu.get(key):
            raise ValueError(f"Mismatched {key}")


def ranks(x):
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (counts.cumsum() - (counts + 1) / 2)[inverse]


def agreement(before, after, profile, *, labels=("cpu", "gpu")):
    a, b = labels
    if not before or before.keys() != after.keys():
        raise ValueError("Different motion selection")
    for i, row in before.items():
        x, y = row[profile], after[i][profile]
        length = round(x["steps"] / x["progress"])
        if any(abs(m["steps"] / m["progress"] - length) > 1e-7 for m in (x, y)):
            raise ValueError(f"Different motion length at clip {i}")
    diff = paired(before, after, profile)
    lost, recovered, common = diff["lost"], diff["recovered"], diff["common_failed"]
    ids = sorted(before.keys() - set(common) - set(lost) - set(recovered))
    quality = diff["paired"]
    result = {
        "count": len(before),
        f"{a}_failures": len(common) + len(recovered),
        f"{b}_failures": len(common) + len(lost),
        "coverage_delta_pp": 100 * (len(recovered) - len(lost)) / len(before),
        "lost": lost,
        "recovered": recovered,
        "failures_match": not lost and not recovered,
        "different_failure_step": sum(
            before[i][profile]["steps"] != after[i][profile]["steps"] for i in common
        ),
        "common_success": len(ids),
        "paired": {a: quality["baseline"], b: quality["candidate"]} if ids else {},
        "delta_mm": None,
        "spearman": None,
    }
    if ids:
        x, y = [np.array([rows[i][profile]["mpjpe_mm"] for i in ids]) for rows in (before, after)]
        result[f"{a}_mm"] = float(x.mean())
        result[f"{b}_mm"] = float(y.mean())
        rho = float(np.corrcoef(ranks(x), ranks(y))[0, 1]) if np.ptp(x) and np.ptp(y) else None
        result.update(
            delta_mm=float((y - x).mean()),
            p95_abs_delta_mm=float(np.percentile(abs(y - x), 95)),
            spearman=rho,
        )
    return result


def verified_fixture(stage, cpu):
    """Early CPU summaries recorded the check digest only in the export ledger."""
    if "check_sha256" in cpu:
        return cpu
    folder = stage.parent
    record = read(folder / "export.json")
    digest = sha(folder / "policy.check.npz")
    if not (
        cpu["policy_sha256"] == record["policy_sha256"] == sha(folder / "policy.onnx")
        and digest == record["check_sha256"]
    ):
        raise ValueError("CPU export does not match the archived policy and check fixture")
    return cpu | {"check_sha256": digest}


def diagnostic_rows(gpu_path, gpu):
    """Check the diagnostic envelope before using its nested motion selection."""
    if (
        gpu["protocol"] != "g1-mjwarp-experimental-v1"
        or gpu.get("diagnostic_only") is not True
        or gpu.get("scope") != "diagnostic"
        or not gpu.get("profiles")
    ):
        raise ValueError("Expected experimental MJWarp replay")
    path = gpu_path / "clips.jsonl"
    if sha(path) != gpu["clips_sha256"]:
        raise ValueError("GPU results changed")
    return checked_rows(gpu_path, gpu["selection"] | {"count": gpu["count"], "profiles": gpu["profiles"]})


def compare(cpu_path, gpu_path):
    cpu, base = replay(cpu_path)
    gpu = read(gpu_path / "summary.json")
    rows = diagnostic_rows(gpu_path, gpu)
    check_inputs(verified_fixture(cpu_path, cpu), gpu)
    if not gpu["profiles"].keys() <= cpu["profiles"].keys():
        raise ValueError("Missing replay profiles")
    return {
        "diagnostic_only": True,
        "cpu_summary": sha(cpu_path / "summary.json"),
        "cpu_check_from_export": "check_sha256" not in cpu,
        "gpu_summary": sha(gpu_path / "summary.json"),
        "profiles": {p: agreement(base, rows, p) for p in gpu["profiles"]},
    }


def gpu_pair(first, second):
    """Compare two GPU replays of one policy, including same-mode repeats."""
    digests = [sha(d / "summary.json") for d in (first, second)]
    if digests[0] == digests[1]:
        raise ValueError("Both replays have the same summary")
    a, b = (read(d / "summary.json") for d in (first, second))
    for run in (a, b):
        mode = run.get("determinism")
        strict = run.get("deterministic_physics")
        if mode not in ("ordered", "strict", "off") or strict is not (mode == "strict"):
            raise ValueError("Inconsistent MJWarp determinism settings")
    versions = ("implementation", "gpu", "mujoco", "mujoco_warp", "warp", "torch", "numpy")
    settings = ("selection", "batch", "scheduled_steps", "jacobian", "multiccd", "epa_horizon")
    for key in versions + settings:
        if a.get(key) is None or a[key] != b.get(key):
            raise ValueError(f"Mismatched {key}")
    check_inputs(a, b)
    left, right = diagnostic_rows(first, a), diagnostic_rows(second, b)
    if list(a["profiles"]) != list(b["profiles"]) or list(left) != list(right):
        raise ValueError("Different profile or motion order")
    profiles = {}
    for p in a["profiles"]:
        stats = agreement(left, right, p, labels=("a", "b"))
        stats["identical"] = sum(row[p] == right[i][p] for i, row in left.items())
        profiles[p] = stats
    return {
        "diagnostic_only": True,
        "a_summary": digests[0],
        "b_summary": digests[1],
        "mode_a": a["determinism"],
        "mode_b": b["determinism"],
        "same_clip_bytes": a["clips_sha256"] == b["clips_sha256"],
        "profiles": profiles,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path, help="CPU replay, or the first GPU replay with --gpu-pair")
    p.add_argument("gpu", type=Path)
    p.add_argument("--gpu-pair", action="store_true", help="Compare two GPU runs of the same policy")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    compare_runs = gpu_pair if a.gpu_pair else compare
    save(a.out, compare_runs(a.reference, a.gpu))


if __name__ == "__main__":
    main()
