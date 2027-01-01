"""CPU-only resumable blind-policy trials. One trajectory per ORT inference stream."""

import base64
import json
from functools import lru_cache

import mujoco as mj
import numpy as np
import onnxruntime as ort

from .. import adapter, shards, sim
from ..boards import checkpoint_ledger
from ..catalog import BONES
from ..compare import read
from ..data import sha
from ..evaluate import save
from ..score import verified_digest
from ..shared_cache import model_digest
from . import transaction
from .freeze import HORIZON, PROTOCOL
from .metrics import TRACE, score
from .physics import Course, simulate
from .scenes import SCENES, build, digest

CHUNK = 8  # checkpoint granularity only, never the ONNX batch size


def candidate(root, spec, cutoff=1800):
    """Select the last save by the cutoff. Anchor all slices to the same final BONES receipt."""
    if cutoff not in (600, 1200, 1800):
        raise ValueError("Use a 10, 20 or 30 minute Budget30 slice")
    info = read(root / "run.json")
    method, seed = info["method"], info["seed"]
    versions = {}
    adapter.identify(info, versions)
    source = spec["source"]
    if (
        info["status"] != "completed"
        or (root / "pilot.txt").exists()
        or info.get("timing_eligible") is False
        or "H100" not in info.get("gpu", "")
        or info["budget_s"] != 1800
        or info["recipe"] != "budget30"
        or type(seed) is not int
        or seed not in (0, 1, 2, 3)
        or any(info[k] != source[k] for k in ("scope", "protocol", "revision", "states", "fixture_sha256"))
    ):
        raise ValueError("Expected a completed BONES Budget30 run with matching input hashes")
    ledger = checkpoint_ledger(root, 1800)
    record = ledger[-1]
    folder = root / "eval" / record["file"]
    checksum = verified_digest(folder, record, info)
    path = folder / "policy.onnx"
    check = sha(path.with_suffix(".check.npz"))
    receipt = folder / "final/summary.json"
    flat = read(receipt)
    if (
        flat["count"] != BONES.clips
        or set(flat["profiles"]) != set(sim.PROFILES)
        or any(flat[k] != v for k, v in source.items())
        or flat["policy_sha256"] != checksum
        or flat.get("check_sha256", check) != check
        or flat["xml_sha256"] != spec["xml_sha256"]
        or flat["mujoco"] != mj.__version__
        or flat["ort"] != ort.__version__
    ):
        raise ValueError("The complete flat BONES replay receipt does not match this export")
    final_policy = checksum
    if cutoff < 1800:
        eligible = [r for r in ledger if r["seconds"] <= cutoff]
        if not eligible:
            raise ValueError(f"No save at or before {cutoff} seconds")
        record = eligible[-1]
        folder = root / "eval" / record["file"]
        checksum = verified_digest(folder, record, info)
        path = folder / "policy.onnx"
        check = sha(path.with_suffix(".check.npz"))
    policy = sim.Policy(path)
    return path, {
        "method": method,
        "seed": seed,
        "training": list(versions[method]),
        "budget_s": 1800,
        "cutoff_s": cutoff,
        "final_policy_sha256": final_policy,
        "recipe": "budget30",
        "file": record["file"],
        "seconds": record["seconds"],
        "checkpoint_sha256": record["sha256"],
        "policy_sha256": checksum,
        "check_sha256": check,
        "interface": "residual" if policy.residual else "pose" if policy.pose else "standard",
        "onnx_max_abs_error": policy.parity,
        "run_sha256": sha(root / "run.json"),
        "ledger_sha256": sha(root / "checkpoints.json"),
        "export_sha256": sha(folder / "export.json"),
        "flat_summary_sha256": sha(receipt),
    }


@lru_cache(maxsize=1)
def _worker(bundle, policy, checksum, fixture):
    if sha(policy) != checksum or sha(policy.with_suffix(".check.npz")) != fixture:
        raise ValueError("Changed terrain policy or parity fixture")
    motions, initial = (
        np.load(bundle / name, allow_pickle=False, mmap_mode="r") for name in ("motions.npy", "initial.npy")
    )
    return sim.Policy(policy), motions, initial


@lru_cache(maxsize=1)
def _course(xml, key, expected):
    scene = SCENES[key]
    model = build(xml, scene)
    if model_digest(model) != expected:
        raise ValueError("Compiled G1 course differs from the frozen scene")
    return Course(model, scene)


def _flat_control(course, policy, clip, trace):
    """Every flat trial has a second scalar v1 rollout on the same aligned window."""
    original = sim.rollouts(course.model, policy, [clip], "nominal")[clip[0]]
    actual = score(trace, course.scene, len(clip[1]) - 1)
    if (
        original["steps"] != actual["steps"]
        or original["failed"] == actual["survived"]
        or any(abs(original[k] - actual[k]) > 1e-12 for k in ("mpjpe_mm", "root_xy_cm", "joint_mae_deg"))
    ):
        raise ValueError(f"Flat scalar v1 control mismatch in motion {clip[0]}")


def _batch(job, timings=None):
    bundle, xml, path, checksum, fixture, model_sha, clips, (key,) = job
    policy, frames, initial = _worker(bundle, path, checksum, fixture)
    course = _course(xml, key, model_sha)
    group = []
    for clip_id, j, n in clips:
        clip = (clip_id, frames[j, : n + 1], initial[j])
        trace = simulate(course, policy, clip)
        if key == "flat":
            _flat_control(course, policy, clip, trace)
        # Journal seals the packets themselves so an interruption cannot orphan a trace.
        group.append({"id": clip_id, key: base64.b64encode(trace.tobytes()).decode("ascii")})
    return group


def _inputs(spec, evidence):
    return {
        "protocol": PROTOCOL,
        "manifest_sha256": spec["manifest_sha256"],
        "diagnostic_only": True,
        "batch": 1,
        "profile": "nominal",
        "policy": evidence,
        "ort": ort.__version__,
        "runner_sha256": sha(__file__),
        "journal_sha256": sha(shards.__file__),
        "transaction_sha256": sha(transaction.__file__),
        "chunk": CHUNK,
    }


def _shape(spec):
    return (len(spec["scenes"]), len(spec["selection"]), HORIZON)


def parts(spec):
    return len(spec["scenes"]) * ((len(spec["selection"]) + CHUNK - 1) // CHUNK)


def _jobs(bundle, spec, xml, path, evidence):
    clips = [(r["id"], j, r["steps"]) for j, r in enumerate(spec["selection"])]
    for key, scene in spec["scenes"].items():
        for start in range(0, len(clips), CHUNK):
            yield (
                bundle,
                xml,
                path,
                evidence["policy_sha256"],
                evidence["check_sha256"],
                scene["model_sha256"],
                clips[start : start + CHUNK],
                (key,),
            )


def _trials(bundle, spec, raw):
    """Regenerate metrics in manifest order, independent of worker completion order."""
    if raw.shape != _shape(spec) or raw.dtype != TRACE:
        raise ValueError("Incorrect trace layout")
    frames = np.load(bundle / "motions.npy", mmap_mode="r", allow_pickle=False)
    for i, key in enumerate(spec["scenes"]):
        for j, r in enumerate(spec["selection"]):
            packet = raw[i, j]
            n = int(np.count_nonzero(packet["ref"][:, 2]))
            if n == 0 or packet[n:].view(np.uint8).any():
                raise ValueError("Missing trajectory or nonzero trace padding")
            expected = frames[j, 1 : n + 1][:, [0, 1, 2, 11]]
            if not np.array_equal(packet["ref"][:n], expected):
                raise ValueError("Trace does not match frozen reference")
            result = score(packet[:n], SCENES[key], r["steps"])
            yield {"scene": key, "id": r["id"], **result}


def run(bundle, spec, xml, path, evidence, out, workers, guard=None):
    inputs = _inputs(spec, evidence)
    scenes = {k: i for i, k in enumerate(spec["scenes"])}
    slots = {r["id"]: j for j, r in enumerate(spec["selection"])}
    _worker.cache_clear()
    _course.cache_clear()
    with transaction.publish(out, inputs, CHUNK, workers, parts(spec)) as (target, journal):
        target.chmod(0o700)
        trace = target / "trace.npy"
        raw = np.lib.format.open_memmap(trace, mode="w+", dtype=TRACE, shape=_shape(spec))
        jobs = _jobs(bundle, spec, xml, path, evidence)
        for group in shards.run_batches(jobs, _batch, workers, None, journal, guard):
            for entry in group:
                (key,) = entry.keys() - {"id"}
                packet = np.frombuffer(base64.b64decode(entry[key], validate=True), dtype=TRACE)
                raw[scenes[key], slots[entry["id"]], : len(packet)] = packet
        raw.flush()
        if (
            inputs != _inputs(spec, evidence)
            or sha(path) != evidence["policy_sha256"]
            or sha(path.with_suffix(".check.npz")) != evidence["check_sha256"]
            or any(sha(bundle / name) != h for name, h in spec.get("files", {}).items())
        ):
            raise ValueError("Changed terrain replay inputs during a run")
        progress = journal.record()
        rows = target / "trials.jsonl"
        steps = 0
        with rows.open("w") as f:
            for row in _trials(bundle, spec, raw):
                f.write(json.dumps(row, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n")
                steps += row["steps"]
        del raw
        result = {
            "inputs": inputs,
            "count": len(scenes) * len(slots),
            "v1_flat_checks": len(slots),
            "steps": steps,
            "trace_sha256": sha(trace),
            "trials_sha256": sha(rows),
            "workers": workers,
            "resumed": progress["resumed_clips"],
            "active_s": progress["active_s"],
        }
        save(target / "summary.json", result)
    return result


def audit(bundle, spec, out):
    summary = read(out / "summary.json")
    inputs = summary["inputs"]
    trace = out / "trace.npy"
    trials = out / "trials.jsonl"
    if inputs != _inputs(spec, inputs["policy"]) or sha(trace) != summary["trace_sha256"]:
        raise ValueError("Terrain trace or frozen inputs differ")
    if sha(trials) != summary["trials_sha256"]:
        raise ValueError("Terrain trials changed")
    raw = np.load(trace, allow_pickle=False, mmap_mode="r")
    rows = []
    with trials.open() as f:
        for expected, line in zip(_trials(bundle, spec, raw), f, strict=True):
            if digest(json.loads(line)) != digest(expected):
                raise ValueError("Terrain measurement cannot be reproduced from trace")
            rows.append(expected)
    if (
        len(rows) != summary["count"]
        or sum(r["steps"] for r in rows) != summary["steps"]
        or summary["v1_flat_checks"] != len(spec["selection"])
    ):
        raise ValueError("Terrain trial count or step total mismatch")
    return summary, rows
