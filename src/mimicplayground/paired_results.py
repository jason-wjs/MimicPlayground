"""Release aggregate, matched-duration S0 results from verified private replays."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from . import paired_replay
from .data import sha
from .evaluate import save
from .paired import HELDOUT, HELDOUT_SHA, TRAIN_SHA
from .paired_goals import load
from .paired_replay import MEASURES, REPLAY, aggregate, successful
from .paired_train import read, simulation_capacity, validate
from .robots import ROBOTS, robot

COUNT = sum(HELDOUT.values())

# G1 uses one playback. H2 and A3 each have a second playback on G1's time grid.
OUTCOMES = (
    ("g1", "native"),
    ("h2", "native"),
    ("a3", "native"),
    ("h2", "g1_duration"),
    ("a3", "g1_duration"),
)


def _outcome_counts(traces, seeds):
    """Keep intervals aligned before counting the five playback outcomes per seed."""
    samples = [traces[(seed, robot), profile] for seed in seeds for robot, profile in OUTCOMES]
    counts = Counter(
        "".join("1" if successful(x) else "0" for x in row) for row in zip(*samples, strict=True)
    )
    return dict(sorted(counts.items()))


def _success_patterns(traces, seed):
    return {"seed": seed, "counts": _outcome_counts(traces, [seed])}


def duration_change(native, matched):
    """Distinguish a loss of coverage from an error change on shared successes."""
    a = {i for i, row in enumerate(native) if successful(row)}
    b = {i for i, row in enumerate(matched) if successful(row)}
    both = sorted(a & b)
    return {
        "both_completed": len(both),
        "lost": len(a - b),
        "recovered": len(b - a),
        "both_failed": len(native) - len(a | b),
        "delta_common": {k: float(np.mean([matched[i][k] - native[i][k] for i in both])) for k in MEASURES}
        if both
        else None,
    }


def training(run, policy, r, proof):
    """Bind the replayed controller to the last saved update and the approved training set."""
    info = read(run / "run.json")
    ledger = read(run / "checkpoints.json")
    ck = ledger[-1]
    folder = run / "eval" / "ckpt_012000.pt"
    audit = read(folder / "export.json")
    if (
        policy["manifest_sha256"] != sha(run / "run.json")
        or policy["recipe"] != "stage1"
        or policy["seed"] != info["seed"]
        or policy["export"] != audit
        or info["status"] != "completed"
        or info["method"] != "s0-partymimic"
        or info["scope"] != "paired304k"
        or info["recipe"] != "stage1"
        or info["timing_eligible"] is not False
        or info["debug"] is not False
        or info["updates"] != 12000
        or type(info["seed"]) is not int
        or info["seed"] < 0
        or info["robot"] != r.name
        or info["protocol"] != r.protocol
        or info["source_sha256"] != TRAIN_SHA
        or info["spec_sha256"] != r.spec_sha256
        or info.get("simulation_capacity") != simulation_capacity(r)
        or info["num_frames"] != proof["packed_frames"]
        or info["manifest_sha256"] != proof["train"]["manifest"]
        or proof["overlap"]
        or proof["protocol"] != r.protocol
        or ck["file"] != folder.name
        or ck["sha256"] != sha(run / "weights" / folder.name)
        or not 0 < ck["seconds"] <= info["budget_s"]
        or ck != audit["checkpoint"]
        or not 0 <= audit["onnx_max_abs_err"] < 1e-4
        or audit["files"] != {n: sha(folder / n) for n in ("policy.yaml", "policy.onnx", "policy.check.npz")}
        or info["training_metrics"] != validate(run, ledger, 12000, info["num_frames"])
    ):
        raise ValueError("Invalid Stage 1 checkpoint, training protocol or ONNX parity")
    version = {
        "engine_sha256": hashlib.sha256(
            json.dumps(info["engine_sha256"], sort_keys=True).encode()
        ).hexdigest(),
        "adapter_sha256": info["adapter_sha256"],
        "exporter_sha256": audit["exporter_sha256"],
    }
    return version, {
        "seed": info["seed"],
        "updates": 12000,
        "simulation_capacity": simulation_capacity(r),
        "checkpoint_s": ck["seconds"],
        "checkpoint_sha256": ck["sha256"],
        "policy_sha256": audit["files"]["policy.onnx"],
        "onnx_max_abs_err": audit["onnx_max_abs_err"],
    }


def evidence(folder, run, goals, work):
    inputs = read(folder / "inputs.json")
    rows = read(folder / "clips.json")
    summary = read(folder / "summary.json")
    r = robot(inputs["robot"])
    stamp, lengths = goals[r.alias]
    targets = goals["g1"][1]
    keys = ["native"] if r.alias == "g1" else ["native", "g1_duration"]
    if (
        summary["inputs_sha256"] != sha(folder / "inputs.json")
        or summary["clips_sha256"] != sha(folder / "clips.json")
        or inputs["source_sha256"] != HELDOUT_SHA
        or inputs["goals"] != stamp
        or inputs["mujoco"] != stamp["mujoco"]
        or stamp["fps"] != 50
        or inputs["protocol"] != r.protocol
        or inputs["evaluation"] != REPLAY
        or inputs["robot"] != r.name
        or inputs["closed_chain"] is not r.closed_chain
        or inputs["physics_hz"] != 500
        or inputs["control_hz"] != 50
        or inputs["wrist_payload_kg"] != 0
        or inputs["start"] != "first-qpos-zero-velocity"
        or inputs["count"] != COUNT
        or inputs["profiles"] != keys
        or inputs["replay_sha256"] != sha(paired_replay.__file__)
        or inputs["target_frames"] != targets
        or [row["id"] for row in rows] != list(range(COUNT))
    ):
        raise ValueError("Invalid robot, goal lengths, solver or replay coverage")
    version = {k: inputs[k] for k in ("mujoco", "ort", "runtime_sha256", "replay_sha256")}
    version["runner_sha256"] = stamp["s0_runner_sha256"]
    record = {"robot": r.alias, "protocol": r.protocol, "seed": None}
    if run is None:
        if inputs["policy"] != {"recipe": "standing-pd"}:
            raise ValueError("Expected a standing control")
    else:
        proof = read(work / f"{r.alias}-verified" / "verification.json")
        training_version, policy = training(run, inputs["policy"], r, proof)
        version.update(training_version)
        record.update(policy)
    for key, value in version.items():
        pattern = "[a-f0-9]{64}" if key.endswith("sha256") else r"[0-9][0-9.]{0,31}"
        if not re.fullmatch(pattern, value):
            raise ValueError("Invalid version or private identifier")
    samples = {p: [row[p] for row in rows] for p in keys}
    profiles = {}
    for key, traces in samples.items():
        if [row["total_steps"] for row in traces] != (lengths if key == "native" else targets):
            raise ValueError("Invalid native or matched replay length")
        profiles[key] = aggregate(traces)
    if profiles != summary["profiles"]:
        raise ValueError("A replay summary disagrees with its clip evidence")
    record["profiles"] = profiles
    if r.alias != "g1":
        if run is None:
            for a, b in zip(samples["native"], samples["g1_duration"], strict=True):
                horizon = min(a["total_steps"], b["total_steps"])
                if min(a["completed_steps"], horizon) != min(b["completed_steps"], horizon):
                    raise ValueError("A standing control changed its fall time before the common horizon")
        record["duration_change"] = duration_change(samples["native"], samples["g1_duration"])
    return version, record, samples


def summarize(work, controls, runs):
    return verified_cohort(work, controls, runs)[0]


def verified_cohort(work, controls, runs):
    """Return the public summary and private aligned evidence for follow-up diagnostics."""
    if bool(controls) == bool(runs):
        raise ValueError("Select either a standing control cohort or Stage 1 controllers")
    goals = {}
    for r in ROBOTS:
        stamp, _, offsets, _ = load(work / f"{r.alias}-goals", r)
        goals[r.alias] = stamp, np.diff(offsets).tolist()
    common = set(range(COUNT))
    records, traces = {}, {}
    runtime = None
    for run, folder in runs or [(None, path) for path in controls]:
        version, row, samples = evidence(folder, run, goals, work)
        key = row["seed"], row["robot"]
        if key in records or (runtime and runtime != version):
            raise ValueError("Duplicate trial or inconsistent training and replay versions")
        runtime = version
        records[key] = row
        for profile, steps in samples.items():
            traces[key, profile] = steps
            common.intersection_update(i for i, step in enumerate(steps) if successful(step))
    seeds = {key[0] for key in records}
    if len(records) != len(seeds) * len(ROBOTS) or (0 in seeds and len(seeds) > 1):
        raise ValueError("Require all robots for each seed and separate calibration")
    seeds = sorted(seeds)
    repeat = {}
    if len(seeds) > 1:
        repeat["across_seeds"] = {"seeds": seeds, "counts": _outcome_counts(traces, seeds)}
    for (key, profile), rows in traces.items():
        records[key]["profiles"][profile]["common_mean"] = (
            aggregate([rows[i] for i in sorted(common)])["complete_mean"] if common else None
        )
    summary = {
        "schema": "paired-results-v1",
        "diagnostic_only": True,
        "recipe": "standing-pd" if controls else "stage1",
        "evaluation": REPLAY,
        "source_sha256": HELDOUT_SHA,
        "runtime": runtime,
        "clips": COUNT,
        "common_completed": len(common),
        "success_patterns": [_success_patterns(traces, seed) for seed in seeds],
        **repeat,
        "runs": [records[seed, r.alias] for seed in seeds for r in ROBOTS],
    }
    return summary, traces, goals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--pd", type=Path, nargs="+", help="Standing control replay directories")
    group.add_argument("--run", type=Path, nargs=2, action="append", metavar=("TRAIN", "REPLAY"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    data = summarize(a.work, a.pd, a.run)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.out.exists():
        raise FileExistsError(a.out)
    save(a.out, data)
    print(json.dumps({"runs": len(data["runs"]), "common_completed": data["common_completed"]}))


if __name__ == "__main__":
    main()
