"""Paired MJWarp diagnostics for one ONNX model. Never merge backend leaderboards."""

import argparse
from pathlib import Path

import numpy as np

from .compare import checked_rows, paired, read, replay
from .data import sha
from .evaluate import save


def check_inputs(cpu, gpu):
    for key in ("scope", "protocol", "revision", "split", "states", "fixture_sha256", "ids_sha256", "init"):
        if not cpu.get(key) or cpu[key] != gpu["selection"].get(key):
            raise ValueError(f"Mismatched {key}")
    for key in ("index_sha256", "names_sha256"):
        if cpu.get(key) != gpu["selection"].get(key):
            raise ValueError(f"Mismatched {key}")
    for key in ("policy_sha256", "xml_sha256", "check_sha256", "ort"):
        if not cpu.get(key) or cpu[key] != gpu.get(key):
            raise ValueError(f"Mismatched {key}")


def ranks(x):
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (counts.cumsum() - (counts + 1) / 2)[inverse]


def agreement(cpu, gpu, profile):
    if not cpu or cpu.keys() != gpu.keys():
        raise ValueError("Different motion selection")
    for i, row in cpu.items():
        x, y = row[profile], gpu[i][profile]
        length = round(x["steps"] / x["progress"])
        if any(abs(m["steps"] / m["progress"] - length) > 1e-7 for m in (x, y)):
            raise ValueError(f"Different motion length at clip {i}")
    diff = paired(cpu, gpu, profile)
    lost, recovered, common = diff["lost"], diff["recovered"], diff["common_failed"]
    ids = sorted(cpu.keys() - set(common) - set(lost) - set(recovered))
    quality = diff["paired"]
    result = {
        "count": len(cpu),
        "cpu_failures": len(common) + len(recovered),
        "gpu_failures": len(common) + len(lost),
        "coverage_delta_pp": 100 * (len(recovered) - len(lost)) / len(cpu),
        "lost": lost,
        "recovered": recovered,
        "failures_match": not lost and not recovered,
        "different_failure_step": sum(cpu[i][profile]["steps"] != gpu[i][profile]["steps"] for i in common),
        "common_success": len(ids),
        "paired": {"cpu": quality["baseline"], "gpu": quality["candidate"]} if ids else {},
        "delta_mm": None,
        "spearman": None,
    }
    if ids:
        x, y = [np.array([rows[i][profile]["mpjpe_mm"] for i in ids]) for rows in (cpu, gpu)]
        rho = float(np.corrcoef(ranks(x), ranks(y))[0, 1]) if np.ptp(x) and np.ptp(y) else None
        result.update(
            cpu_mm=float(x.mean()),
            gpu_mm=float(y.mean()),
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cpu", type=Path)
    p.add_argument("gpu", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    save(a.out, compare(a.cpu, a.gpu))


if __name__ == "__main__":
    main()
