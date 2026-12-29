"""Reconcile the paired-start study with every Motion Decode clip in a private Full replay."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from . import compare, full, full_breakdown, start_probe
from .data import sha
from .replay_queue import await_memory
from .sim import PROFILES

GROUPS = (
    "short",
    "discovery",
    *(f"{s}_{h}" for s in ("slow", "faster") for h in ("low", "reference", "other")),
)
HORIZONS = start_probe.HORIZONS
RUNTIME = ("xml_sha256", "mujoco", "ort", "numpy", "implementation")
SCHEMA = "full-start-population-v1"


def census(motions, starts, excluded, rows):
    """Count original durations eligible for each window, including early failures."""
    speed, low, reference = start_probe.start_bands(motions, starts)
    slow = speed <= start_probe.SLOW_MPS
    if set(rows) != set(range(len(motions))) or any(type(i) is not int or i not in rows for i in excluded):
        raise ValueError("Incomplete replay or unknown discovery ID")
    drop = {motions[i].get("source_sha256") for i in excluded}
    counts = {
        g: {
            str(h): {"clips": 0, "failed": 0, "recordings": set(), "failed_recordings": set()}
            for h in (*HORIZONS, "full")
        }
        for g in GROUPS
    }
    for i, motion in enumerate(motions):
        if motion.get("subset") != "motion_decode":
            continue
        length = motion["resampled_frames"] - 1
        source = motion["source_sha256"]
        m = rows[i]["nominal"]
        steps = m["steps"]
        if (
            type(m["failed"]) is not bool
            or type(steps) is not int
            or not 1 <= steps <= length
            or m["progress"] != steps / length
            or (not m["failed"] and steps != length)
        ):
            raise ValueError("Inconsistent full replay length")
        if length + 1 < start_probe.FRAMES:
            group = "short"
        elif source in drop:
            group = "discovery"
        else:
            band = "low" if low[i] else "reference" if reference[i] else "other"
            group = ("slow_" if slow[i] else "faster_") + band
        for h in (*HORIZONS, "full"):
            if h != "full" and length < h:
                continue
            cell = counts[group][str(h)]
            cell["clips"] += 1
            cell["recordings"].add(source)
            if m["failed"] and (h == "full" or steps <= h):
                cell["failed"] += 1
                cell["failed_recordings"].add(source)
    for group in counts.values():
        for cell in group.values():
            for key in ("recordings", "failed_recordings"):
                cell[key] = len(cell[key])
    return counts


def compare_prefixes(pairs, prefix, rows):
    """Return paired 2x2 counts indexed by short-clip and full-clip failure flags."""
    short = start_probe.failure_steps(pairs, prefix)
    if any(i not in rows for pair in pairs for i in pair):
        raise ValueError("Missing paired motion in full replay")
    measures = (rows[i]["nominal"] for pair in pairs for i in pair)
    complete = np.array([m["steps"] if m["failed"] else start_probe.FRAMES for m in measures]).reshape(-1, 2)
    result = {}
    for h in HORIZONS:
        code = (short <= h) * 2 + (complete <= h)
        result[str(h)] = {
            band: np.bincount(col, minlength=4).reshape(2, 2).tolist()
            for band, col in zip(("low", "reference"), code.T, strict=True)
        }
    return result


def collect(store, xml, exclude, prefix, replay):
    pairs, (signature, _) = start_probe.prepare(store, xml, exclude)
    raw = exclude.read_bytes()
    brief, samples = compare.replay(prefix)
    if (
        hashlib.sha256(raw).hexdigest() != signature["exclusions_sha256"]
        or any(brief.get(k) != v for k, v in signature.items())
        or brief["xml_sha256"] != sha(xml)
        or set(brief["profiles"]) != {"nominal"}
        or brief["workers"] != 1
        or brief["batch"] != min(96, 2 * len(pairs))
    ):
        raise ValueError("Incompatible discovery list or paired replay")
    meta, motions, rows = full_breakdown.evidence(store, replay)
    if (
        meta["scope"] != full.SCOPE
        or meta["split"] != "full"
        or meta["init"] != "p_init"
        or set(meta["profiles"]) not in ({"nominal"}, set(PROFILES))
        or any(meta[k] != brief[k] for k in (*RUNTIME, "policy_sha256", "check_sha256"))
    ):
        raise ValueError("Expected a complete full replay of the same policy and runtime")
    frames = np.load(store / "states.npy", mmap_mode="r", allow_pickle=False)
    starts = frames[[m["start"] for m in motions]]
    return {
        "schema": SCHEMA,
        "diagnostic_only": True,
        "protocol": meta["protocol"],
        "policy_sha256": meta["policy_sha256"],
        "runtime": {k: meta[k] for k in RUNTIME},
        "selection_sha256": signature["ids_sha256"],
        "pairs": len(pairs),
        "profile": "nominal",
        "control_hz": 50,
        "primary_step": 100,
        "groups": census(motions, starts, json.loads(raw)["ids"], rows),
        "prefix_vs_full": compare_prefixes(pairs, samples, rows),
    }


def _check_group(name, windows):
    fields = {"clips", "failed", "recordings", "failed_recordings"}
    if windows.keys() != {*(str(h) for h in HORIZONS), "full"}:
        raise ValueError("Incomplete start population history")
    for m in windows.values():
        if m.keys() != fields or any(type(v) is not int or v < 0 for v in m.values()):
            raise ValueError("Invalid start population counts")
        n, f, r, t = (m[k] for k in ("clips", "failed", "recordings", "failed_recordings"))
        if r > n or t > r or t > f or r - t > n - f or bool(n) != bool(r) or bool(f) != bool(t):
            raise ValueError("Impossible numbers of recordings and failures")
    whole = windows["full"]
    prev = None
    for h in HORIZONS:
        m = windows[str(h)]
        if (
            name != "short"
            and any(m[k] != whole[k] for k in ("clips", "recordings"))
            or any(m[k] > whole[k] for k in fields)
        ):
            raise ValueError("Inconsistent population for fixed horizons")
        if prev is not None:
            removed = prev["clips"] - m["clips"]
            if (
                removed < 0
                or not 0 <= prev["recordings"] - m["recordings"] <= removed
                or prev["failed"] - m["failed"] > removed
                or prev["failed_recordings"] - m["failed_recordings"] > removed
            ):
                raise ValueError("Inconsistent failure counts across windows")
        prev = m


def _overlap(matrix, count, short_fails, group):
    if (
        not isinstance(matrix, list)
        or len(matrix) != 2
        or any(not isinstance(row, list) or len(row) != 2 for row in matrix)
        or any(type(v) is not int or v < 0 for row in matrix for v in row)
    ):
        raise ValueError("Expected a two by two paired failure table")
    (passed, full_only), (short_only, both) = matrix
    failed = full_only + both
    # Each pair represents one distinct recording within each height band.
    if (
        sum(map(sum, matrix)) != count
        or short_only + both != short_fails
        or failed > group["failed_recordings"]
        or count > group["recordings"]
        or passed + short_only > group["clips"] - group["failed"]
    ):
        raise ValueError("Prefix table disagrees with paired or full replay")
    return failed, full_only + short_only


def checked(report, paired, trial, decode):
    """Match full, paired and source timing aggregates. Return counts only."""
    shared = {"protocol", "runtime", "selection_sha256", "pairs", "control_hz", "primary_step", "profile"}
    times = [str(h) for h in HORIZONS]
    if (
        report.keys() != shared | {"schema", "policy_sha256", "diagnostic_only", "groups", "prefix_vs_full"}
        or report["schema"] != SCHEMA
        or report["diagnostic_only"] is not True
        or any(report[k] != paired[k] for k in shared)
        or report["policy_sha256"] != trial["policy_sha256"]
        or report["prefix_vs_full"].keys() != set(times)
        or report["groups"].keys() != set(GROUPS)
    ):
        raise ValueError("Incompatible start population and paired study")
    for name, windows in report["groups"].items():
        _check_group(name, windows)
    totals = {
        "50": decode["windows"][0],
        "100": decode["windows"][1],
        "full": [decode["clips"], decode["failed"]],
    }
    for h, expected in totals.items():
        if [sum(w[h][k] for w in report["groups"].values()) for k in ("clips", "failed")] != expected:
            raise ValueError("Start population does not match full replay timing")
    result, prev = {}, {}
    for h in times:
        groups = {g: w[h] for g, w in report["groups"].items()}
        table = report["prefix_vs_full"][h]
        if table.keys() != {"low", "reference"}:
            raise ValueError("Expected both paired height bands")
        cells = trial["steps"][h]
        row = {
            k: sum(groups[g][field] for g in GROUPS[2:])
            for k, field in (("eligible", "clips"), ("failed", "failed"))
        }
        row["disagreements"] = 0
        for band in ("low", "reference"):
            group = groups["slow_" + band]
            failed, changed = _overlap(
                table[band], report["pairs"], cells[band + "_only"] + cells["both"], group
            )
            if failed < prev.get(band, 0):
                raise ValueError("Paired full failures cannot decrease")
            prev[band] = failed
            row[band], row[band + "_failed"] = group["clips"], group["failed"]
            row["disagreements"] += changed
            if band == "low":
                row["paired_low_failed"] = failed
        result[h] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("store", "xml", "exclude", "prefix", "replay", "out"):
        parser.add_argument("--" + flag, required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    if args.out.exists():
        raise FileExistsError(args.out)
    await_memory(12288, 90)
    record = collect(args.store, args.xml, args.exclude, args.prefix, args.replay)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as dest:
        dest.write(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v["100"] for k, v in record["groups"].items()}))


if __name__ == "__main__":
    main()
