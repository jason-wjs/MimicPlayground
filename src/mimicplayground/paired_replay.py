"""CPU-only S0 Sparse5 transfer diagnostics on paired held-out trajectories."""

import argparse
import json
import math
import os
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
import onnxruntime as ort

from .data import sha
from .evaluate import save
from .paired import HELDOUT, HELDOUT_SHA, TRAIN_SHA
from .paired_goals import load
from .robots import robot
from .shards import publication, run_batches

REPLAY = "paired-heldout-s0-v2"
NUMERICAL = ("BADQPOS", "BADQVEL", "BADQACC", "BADCTRL")
MEASURES = (
    "max_tilt_deg",
    "pelvis_pos_err_m",
    "torso_ori_err_deg",
    "wrist_pos_err_m",
    "ankle_pos_err_m",
    "foot_slip_mps",
    "torque_sat_ratio",
)


def set_duration(kp, n):
    """Match start/end phase and the G1 clip length. Interpolate orientations on the unit sphere."""
    if n < 2 or len(kp) < 2 or kp.shape[1:] != (6, 7) or not np.isfinite(kp).all():
        raise ValueError("Invalid Sparse5 trajectory or target duration")
    q = kp[..., 3:].astype(np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.max(np.abs(norm - 1)) > 1e-3:
        raise ValueError("Non-unit target quaternion")
    if n == len(kp):
        return kp
    q /= norm
    # Unwrap whole sequences, so a sign flip in the source cannot introduce a discontinuity.
    sign = np.where(np.sum(q[:-1] * q[1:], axis=-1, keepdims=True) < 0, -1, 1)
    q[1:] *= np.cumprod(sign, axis=0)
    ticks = np.linspace(0, len(kp) - 1, n)
    left = np.minimum(ticks.astype(np.int64), len(kp) - 2)
    a = (ticks - left)[:, None, None]
    start, end = q[left], q[left + 1]
    angle = np.arccos(np.clip(np.sum(start * end, axis=-1, keepdims=True), 0, 1)) / np.pi
    u = (1 - a) * np.sinc((1 - a) * angle) * start + a * np.sinc(a * angle) * end
    data = np.empty((n, 6, 7), np.float32)
    data[..., :3] = (1 - a) * kp[left, :, :3] + a * kp[left + 1, :, :3]
    data[..., 3:] = u / np.linalg.norm(u, axis=-1, keepdims=True)
    return data


class _NumericalStop(Exception):
    """Stop before S0 can measure an automatically reset state or advance another tick."""


def simulate(evaluator, policy, ref, initial):
    """Start in the reference pose and check each PD interval before it can enter the metrics."""
    reset = evaluator.reset
    step = evaluator._apply_pd_and_step
    completed = 0

    def start():
        reset(root_pos=initial[:3], root_quat=initial[3:7], joint_pos=initial[7:])
        if evaluator.data.warning.number.any():
            raise ValueError("Simulation warning during S0 initial pose projection")

    def checked_step(*args, step_idx, **kwargs):
        nonlocal completed
        if step_idx != completed:
            raise ValueError("Unexpected S0 control step")
        before = evaluator.data.time
        saturation = step(*args, step_idx=step_idx, **kwargs)
        # S0 clears last_step_blowup at the start of *every* control interval.
        # After a bad state MuJoCo may auto-reset and appear stable at the end.
        warnings = evaluator.data.warning.number
        if warnings.any():
            names = [name for name in NUMERICAL if warnings[getattr(mj.mjtWarning, "mjWARN_" + name)]]
            if len(names) != 1 or int(warnings.sum()) != 1:
                raise ValueError("Unexpected or multiple MuJoCo warnings in S0 replay")
            raise _NumericalStop(names[0])
        if evaluator.last_step_blowup or not math.isclose(evaluator.data.time - before, 0.02, abs_tol=1e-9):
            raise ValueError("Unexplained reset or truncated S0 control interval")
        completed += 1
        return saturation

    evaluator.reset = start
    evaluator._apply_pd_and_step = checked_step
    try:
        row = evaluator.eval_trajectory(ref, policy=policy)
        if (
            evaluator.last_step_blowup
            or row["total_steps"] != len(ref)
            or row["completed_steps"] + int(row["fell"]) != completed
        ):
            raise ValueError("Unstable or truncated S0 simulation")
        return row
    except _NumericalStop as exc:
        return {
            "numerical_stop": str(exc),
            "fell": False,
            "completed_steps": completed,
            "total_steps": len(ref),
            "completion_ratio": round(completed / len(ref), 4),
        }
    finally:
        evaluator.reset = reset
        evaluator._apply_pd_and_step = step


def successful(row):
    return not row["fell"] and "numerical_stop" not in row


def aggregate(rows):
    """Failed clips contribute to progress. A successful-trace error compares complete clips only."""
    if not rows:
        raise ValueError("Expected held-out measurements")
    warnings = Counter()
    measured = []
    for row in rows:
        done, n = row["completed_steps"], row["total_steps"]
        if (
            type(n) is not int
            or type(done) is not int
            or n < 2
            or not 0 <= done <= n
            or round(done / n, 4) != row["completion_ratio"]
        ):
            raise ValueError("Inconsistent paired metrics, termination or coverage")
        if "numerical_stop" in row:
            if (
                row["numerical_stop"] not in NUMERICAL
                or row["fell"] is not False
                or done == n
                or any(k in row for k in MEASURES)
            ):
                raise ValueError("Invalid numerical stop or metrics after a failed simulation")
            warnings[row["numerical_stop"]] += 1
        else:
            if (
                row["fell"] is not (done < n)
                or any(not math.isfinite(row[k]) or row[k] < 0 for k in MEASURES)
                or row["torque_sat_ratio"] > 1
            ):
                raise ValueError("Inconsistent paired metrics or termination")
            measured.append(row)

    def means(items):
        return {k: float(np.mean([row[k] for row in items])) for k in MEASURES} if items else None

    complete = [row for row in measured if successful(row)]
    total = sum(row["total_steps"] for row in rows)
    completed = sum(row["completed_steps"] for row in rows)
    return {
        "clips": len(rows),
        "completed": len(complete),
        "fell": len(measured) - len(complete),
        "numerical_stops": sum(warnings.values()),
        "warning_counts": dict(warnings),
        "total_steps": total,
        "completed_steps": completed,
        "step_fraction": completed / total,
        "completion_macro": float(np.mean([r["completed_steps"] / r["total_steps"] for r in rows])),
        "prefix_mean": means(measured),
        "complete_mean": means(complete),
    }


def _read(path):
    with path.open() as f:
        return json.load(f)


def export(run, r, checkpoint):
    from s0_bridge import export_onnx

    info = _read(run / "run.json")
    if (
        info["status"] != "completed"
        or info["protocol"] != r.protocol
        or info["robot"] != r.name
        or info["source_sha256"] != TRAIN_SHA
        or info["spec_sha256"] != r.spec_sha256
        or info["timing_eligible"] is not False
    ):
        raise ValueError("Expected a completed Paired-304K study for this robot")
    saves = _read(run / "checkpoints.json")
    if checkpoint == "last":
        checkpoint = saves[-1]["file"]
    matches = [x for x in saves if x["file"] == checkpoint]
    src = run / "weights" / checkpoint
    if len(matches) != 1 or src.name != checkpoint or sha(src) != matches[0]["sha256"]:
        raise ValueError("Unknown or changed training checkpoint")
    folder = run / "eval" / checkpoint
    files = ("policy.onnx", "policy.yaml", "policy.check.npz")
    if not folder.exists():
        folder.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=folder.parent) as tmp:
            pending = Path(tmp) / "out"
            pending.mkdir(mode=0o700)
            result = export_onnx.export_checkpoint(
                src, pending / "policy.onnx", robot=r.name, interface="sparse5"
            )
            if not result["parity_ok"] or not 0 <= result["onnx_max_abs_err"] < 1e-4:
                raise ValueError("Sparse5 ONNX export failed parity")
            save(
                pending / "export.json",
                {
                    "checkpoint": matches[0],
                    "exporter_sha256": sha(export_onnx.__file__),
                    "onnx_max_abs_err": result["onnx_max_abs_err"],
                    "files": {n: sha(pending / n) for n in files},
                },
            )
            pending.rename(folder)
    audit = _read(folder / "export.json")
    if (
        matches[0] != audit["checkpoint"]
        or audit["exporter_sha256"] != sha(export_onnx.__file__)
        or not 0 <= audit["onnx_max_abs_err"] < 1e-4
        or audit["files"] != {n: sha(folder / n) for n in files}
    ):
        raise ValueError("Changed ONNX evidence")
    return folder / "policy.yaml", audit, info


@lru_cache(maxsize=1)
def _worker(work, alias, policy_path):
    from s0_bridge.sim2sim import runner

    r = robot(alias)
    _, poses, offsets, kp = load(work / f"{alias}-goals", r)
    spec = runner.get_robot_spec(r.name)
    runtime = runner.Sim2SimEvaluator(spec, closed_chain=r.closed_chain)
    policy = None
    if policy_path:
        cfg = runner.Sparse5PolicyConfig.from_yaml(policy_path)
        if (
            tuple(cfg.joint_names) != r.joints
            or cfg.control_freq_hz != 50
            or Path(cfg.model_path).resolve() != policy_path.with_suffix(".onnx").resolve()
        ):
            raise ValueError("S0 inference order, model or rate mismatch")
        policy = runner.Sparse5RuntimePolicy(cfg, expected_robot=r.name, intra_op_num_threads=1)
    return runtime, policy, poses, offsets, kp


def _batch(job, timings=None):
    work, alias, path, clips, profiles = job
    runtime, policy, poses, offsets, kp = _worker(work, alias, path)
    results = []
    for i, target in clips:
        row = {"id": i}
        ref = kp[offsets[i] : offsets[i + 1]]
        for profile in profiles:
            goal = ref if profile == "native" else set_duration(ref, target)
            row[profile] = simulate(runtime, policy, goal, poses[i])
        results.append(row)
    return results


def replay(a):
    from s0_assets import registry
    from s0_bridge.runtime import sparse5_policy
    from s0_bridge.sim2sim import runner

    r = robot(a.robot)
    work = a.work.resolve()
    if not 0 < a.limit <= sum(HELDOUT.values()) or a.workers < 1:
        raise ValueError("Invalid clips or workers")
    r.verify(Path(registry.__file__).parent)
    spec = registry.get_robot_spec(r.name)
    stamp, _, offsets, _ = load(work / f"{r.alias}-goals", r)
    if (
        stamp["s0_runner_sha256"] != sha(runner.__file__)
        or stamp["reference_xml_sha256"] != sha(spec.mjcf_path)
        or stamp["mujoco"] != mj.__version__
        or stamp["fps"] != 50
        or runner.PHYSICS_HZ != 500
        or runner.CONTROL_HZ != 50
    ):
        raise ValueError("Unexpected solver, model or S0 version")
    lengths = np.diff(offsets)
    profiles = ("native",)
    target = lengths
    if a.g1_duration and r.alias != "g1":
        _, _, reference, _ = load(work / "g1-goals", robot("g1"))
        target = np.diff(reference)
        profiles += ("g1_duration",)
    if a.run:
        policy_path, audit, info = export(a.run.resolve(), r, a.checkpoint)
        policy = {
            "export": audit,
            "seed": info["seed"],
            "recipe": info["recipe"],
            "manifest_sha256": sha(a.run / "run.json"),
        }
    else:
        policy_path, policy = None, {"recipe": "standing-pd"}
    inputs = {
        "protocol": r.protocol,
        "evaluation": REPLAY,
        "source_sha256": HELDOUT_SHA,
        "robot": r.name,
        "policy": policy,
        "count": a.limit,
        "profiles": list(profiles),
        "closed_chain": r.closed_chain,
        "physics_hz": 500,
        "control_hz": 50,
        "start": "first-qpos-zero-velocity",
        "wrist_payload_kg": 0,
        "mujoco": mj.__version__,
        "ort": ort.__version__,
        "goals": stamp,
        "runtime_sha256": sha(sparse5_policy.__file__),
        "replay_sha256": sha(__file__),
        "target_frames": [int(n) for n in target[: a.limit]],
    }
    ordered = sorted(((i, int(target[i])) for i in range(a.limit)), key=lambda c: -lengths[c[0]])
    _worker.cache_clear()
    t = time.monotonic()
    with publication(a.out, inputs, 4, a.workers) as (dest, journal):
        jobs = (
            (work, r.alias, policy_path, ordered[i : i + journal.size], profiles)
            for i in range(0, a.limit, journal.size)
        )
        rows = [row for group in run_batches(jobs, _batch, a.workers, None, journal) for row in group]
        rows.sort(key=lambda x: x["id"])
        if [x["id"] for x in rows] != list(range(a.limit)):
            raise ValueError("Incomplete held-out IDs")
        for row in rows:
            for key in profiles:
                expected = lengths if key == "native" else target
                if row[key]["total_steps"] != expected[row["id"]]:
                    raise ValueError("Incorrect replay length")
        summary = {p: aggregate([row[p] for row in rows]) for p in profiles}
        save(dest / "clips.json", rows)
        save(dest / "inputs.json", inputs)
        save(
            dest / "summary.json",
            {
                "profiles": summary,
                "clips_sha256": sha(dest / "clips.json"),
                "inputs_sha256": sha(dest / "inputs.json"),
                "wall_s": time.monotonic() - t,
                "progress": journal.record(),
            },
        )
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--robot", required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path)
    source.add_argument("--pd-only", action="store_true")
    p.add_argument("--checkpoint", default="last")
    p.add_argument("--g1-duration", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--limit", type=int, default=sum(HELDOUT.values()))
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    print(json.dumps(replay(p.parse_args()), indent=2))


if __name__ == "__main__":
    main()
