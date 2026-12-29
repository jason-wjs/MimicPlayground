"""Recheck a private NablaMimic checkpoint on the G1 held-out fixture and pinned CPU JAX actor."""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mimicplayground import data, full_heldout, full_nabla, nabla, nabla_full, sim
from mimicplayground.g1 import KD, KP, Q0, SCALE
from mimicplayground.score import verified_policy


class Trace:
    """Observe the actual replay entry point, including residual feedback and terminal padding."""

    residual = True
    pose = False

    def __init__(self, policy):
        if not policy.residual or policy.pose:
            raise ValueError("Expected a residual ONNX actor")
        self.policy = policy
        self.rows = []

    def predict(self, inputs):
        action, residual = self.policy.predict(inputs)
        self.rows.append((inputs["history"][0], inputs["reference"][0], action[0], residual[0]))
        return action, residual


def check_trace(model, frames, initial, clip, profile, rows, scale, limits):
    """Reconstruct the first ten controller decisions using an independent MuJoCo state."""
    if len(rows) < 10:
        raise ValueError("Held-out probe did not reach its tenth decision")
    x = frames[0]
    d = mj.MjData(model)
    d.qpos[:3], d.qpos[3:7], d.qpos[7:] = x[:3], sim.quat(x[3:12]), initial
    d.qvel[:3], d.qvel[3:6], d.qvel[6:] = x[12:15], x[3:12].reshape(3, 3).T @ x[15:18], x[47:]
    d.ctrl[:] = initial
    rng = np.random.default_rng([42, clip])
    gain = rng.uniform(0.85, 1.15, 29) if profile == "dr" else 1
    model.actuator_gainprm[:, 0] = KP * gain
    model.actuator_biasprm[:, 1] = -KP * gain
    model.actuator_biasprm[:, 2] = -KD * gain
    model.geom_friction[:, 0] = rng.uniform(0.4, 1.2) if profile == "dr" else 1.0
    delay = (
        rng.integers(1, 5, len(rows))
        if profile == "dr"
        else np.full(len(rows), 4 if profile == "delay20" else 0)
    )
    previous = np.zeros(29)
    robot = np.empty((10, 3, 3))
    history = []
    for t, (hist, reference, action, residual) in enumerate(rows):
        target_frames = frames[np.minimum(t + np.arange(10), len(frames) - 1)]
        np.testing.assert_array_equal(reference, nabla.reference(target_frames[None])[0])
        target = Q0 + SCALE * action
        expected = np.clip(target_frames[1, 18:47] + scale * residual, *limits.T)
        np.testing.assert_allclose(target, expected, rtol=0, atol=1e-6)
        if t >= 10:
            continue
        rot = robot[t]
        mj.mju_quat2Mat(rot.ravel(), d.qpos[3:7])
        anchor = (rot.T @ frames[t, 3:12].reshape(3, 3))[:, :2]
        row = np.concatenate((d.qpos[7:] - Q0, d.qvel[6:], d.qvel[3:6], -rot[2], previous, anchor.ravel()))
        history.extend([row] * (1 if t else 10))
        np.testing.assert_allclose(hist, np.asarray(history[-10:], np.float32), rtol=0, atol=1e-6)
        for substep in range(4):
            if substep >= delay[t]:
                d.ctrl[:] = target
            mj.mj_step(model, d)
        d.ctrl[:] = target
        previous = residual
    hist, reference, action, residual = rows[9]
    return {
        "history": hist,
        "reference": reference,
        "action": action,
        "residual": residual,
        "frames": frames[9:19],
        "robot": robot,
        "clip": clip,
        "profile": profile,
    }


def capture(store, model, actor, weights):
    meta, states, initial, unique = full_heldout.library(store)
    groups = {"100style": {}, "motion_decode": {}}
    for i in unique.tolist():
        motion = meta["motions"][i]
        if motion["resampled_frames"] >= 19:
            groups[motion["subset"]].setdefault(motion["source_sha256"], i)
    samples = []
    for pair in zip(*(group.values() for group in groups.values())):
        for i in pair:
            lo = meta["motions"][i]["start"]
            frames = states[lo : lo + 19]
            profile = sim.PROFILES[len(samples) % len(sim.PROFILES)]
            trace = Trace(actor)
            sim.rollouts(model, trace, [(i, frames, initial[i])], profile)
            samples.append(
                check_trace(
                    model,
                    frames,
                    initial[i],
                    i,
                    profile,
                    trace.rows,
                    weights["action_scale"],
                    weights["ctrlrange"],
                )
            )
        if len(samples) == 8:
            return {k: np.asarray([s[k] for s in samples]) for k in samples[0]}
    raise ValueError("Insufficient independent probe sources")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--nabla-python", type=Path, required=True)
    parser.add_argument("--nabla-root", type=Path, required=True)
    parser.add_argument(
        "--study-out", type=Path, help="Independent probe folder for a fast-rotation study run"
    )
    parser.add_argument(
        "--xml", type=Path, default=ROOT / "external/MimicNow/data/g1_description/g1_29dof.xml"
    )
    args = parser.parse_args()
    os.umask(0o077)
    info = json.loads((args.run / "run.json").read_bytes())
    record = json.loads((args.run / "checkpoints.json").read_bytes())[-1]
    if not re.fullmatch(r"ckpt_(\d{6})\.npz", record["file"]):
        raise ValueError("Invalid NablaMimic checkpoint name")
    export = args.run / "eval" / record["file"]
    if args.study_out is None:
        full_nabla.training(args.run, info, record)
        folder = export
    else:
        from mimicplayground.catalog import BONES, FULL

        recipes = {BONES.scope: nabla_full.CONTROL, FULL.scope: nabla_full.RECIPE}
        if (
            info["method"] != "nablamimic"
            or info.get("timing_eligible") is not False
            or info["status"] != "completed"
            or info["recipe"] != recipes.get(info["scope"])
            or info["seed"] not in (1, 2, 3)
            or args.study_out.resolve().is_relative_to(args.run.resolve())
        ):
            raise ValueError("Use a completed fast-rotation run and a separate private probe folder")
        folder = args.study_out
        folder.mkdir(parents=True, exist_ok=True)
    policy = verified_policy(export, record)
    weight = args.run / "weights" / record["file"]
    if data.sha(weight) != record["sha256"]:
        raise ValueError("Unexpected checkpoint digest")
    if data.sha(args.xml) != full_heldout.XML_SHA:
        raise ValueError("Expected the G1 replay model")
    nabla_full.scene(args.nabla_root)
    with np.load(weight, allow_pickle=False) as weights:
        samples = capture(args.store, sim.build_model(args.xml), sim.Policy(policy), weights)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        JAX_PLATFORMS="cpu",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=str(args.nabla_root.resolve() / "src"),
    )
    verifier = ROOT / "tools/nabla_parity.py"
    with tempfile.TemporaryDirectory(dir=folder) as directory:
        probe = Path(directory) / "heldout-probe.npz"
        np.savez(probe, **samples)
        command = [args.nabla_python, verifier, weight, probe]
        parity = json.loads(subprocess.check_output(command, env=env, timeout=180))
        full_nabla.check_errors(parity)
        report = parity | {
            "selection_sha256": full_heldout.SELECTION_SHA,
            "xml_sha256": data.sha(args.xml),
            "fixture_sha256": full_heldout.FIXTURE_SHA,
            "policy_sha256": data.sha(policy),
            "source_sha256": record["sha256"],
            "private_probe_sha256": data.sha(probe),
            "capture_sha256": data.sha(Path(__file__)),
            "verifier_sha256": data.sha(verifier),
            "decisions": 10,
            "profiles": dict(Counter(samples["profile"])),
        }
        evidence = Path(directory) / "heldout-parity.json"
        evidence.write_text(json.dumps(report, indent=2, allow_nan=False))
        probe.replace(folder / probe.name)
        evidence.replace(folder / evidence.name)
    full_nabla.verify_probe(record, policy, folder)
    print(json.dumps(parity))


if __name__ == "__main__":
    main()
