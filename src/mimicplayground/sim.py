"""Independent, non-real-time CPU MuJoCo replay. No training framework imports."""

import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
import onnxruntime as ort

from .g1 import ARMATURE, JOINTS, KD, KP, LIMIT, Q0, SCALE, TRACKED, goal, heading

PROFILES = ("nominal", "delay20", "dr")
DT = 0.02


def build_model(xml):
    root = ET.parse(xml).getroot()
    root.find("compiler").set("meshdir", str(Path(xml).resolve().parent))
    ET.SubElement(root.find("worldbody"), "geom", name="floor", type="plane", size="0 0 .1")
    acts = ET.SubElement(root, "actuator")
    for name, kp, kd, arm, limit in zip(JOINTS, KP, KD, ARMATURE, LIMIT):
        j = root.find(f".//joint[@name='{name}']")
        j.set("armature", str(arm))
        ET.SubElement(
            acts,
            "position",
            joint=name,
            kp=str(kp),
            kv=str(kd),
            forcerange=f"{-limit} {limit}",
            forcelimited="true",
        )
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    model.opt.timestep = DT / 4
    model.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    if (model.nq, model.nv, model.nu) != (36, 35, 29) or [
        model.joint(i).name for i in range(1, 30)
    ] != JOINTS:
        raise ValueError("G1 SDK joint order mismatch")
    return model


def quat(r):
    q = np.empty(4)
    mj.mju_mat2Quat(q, np.ascontiguousarray(r, dtype=np.float64).reshape(9))
    return q


def failed(z, zz, ref):
    return bool(abs(z - ref[2]) > 0.25 or abs(zz - ref[11]) > 0.8)


class Policy:
    def __init__(self, path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.names = {i.name for i in self.session.get_inputs()}
        self.party = self.names == {"proprio", "root_quat_hist", "ref_joint_pos", "ref_root"}
        if not self.party and self.names != {"history", "goal"}:
            raise ValueError(f"Unsupported ONNX inputs {self.names}")
        with np.load(Path(path).with_suffix(".check.npz"), allow_pickle=False) as checks:
            ref = checks["action"]
            if len(ref) != 8 or not np.isfinite(ref).all():
                raise ValueError("Invalid parity fixture")
            pred = np.stack([self.run({k: checks[k][i] for k in self.names}) for i in range(len(ref))])
            np.testing.assert_allclose(pred, ref.reshape(len(ref), 29), atol=1e-4, rtol=1e-5)
            self.parity = float(np.max(abs(pred - ref.reshape(len(ref), 29))))

    def run(self, inputs):
        a = self.session.run(["action"], inputs)[0].reshape(29)
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite policy output")
        return a

    def inputs(self, d, rot, prev, frames, roots, t, history):
        obs = np.concatenate((d.qpos[7:] - Q0, d.qvel[6:], d.qvel[3:6], -rot[2], prev))
        if self.party:
            extra = np.r_[d.qpos[3:7], roots[t, 3:]]
        else:
            extra = (rot.T @ frames[t, 3:12].reshape(3, 3))[:, :2].flatten()
        row = np.r_[obs, extra]
        if t == 0:
            history[:] = row
        else:
            history[:-1] = history[1:]
            history[-1] = row
        if self.party:
            return {
                "proprio": history[:, :93].flatten(),
                "root_quat_hist": history[:, 93:].flatten(),
                "ref_joint_pos": frames[t : t + 12, 18:47].flatten(),
                "ref_root": roots[t : t + 12].flatten(),
            }
        return {"history": history[None], "goal": goal(frames[t : t + 11])}


def rollout(model, policy, x, profile, clip_id=0):
    if len(x) < 2 or x.shape[1] != 76 or not np.isfinite(x).all():
        raise ValueError("Invalid reference")
    if profile not in PROFILES:
        raise ValueError("Unknown profile")
    rng = np.random.default_rng([42, clip_id])
    # Reset all randomized parameters before every rollout, including nominal.
    gain = rng.uniform(0.85, 1.15, 29) if profile == "dr" else 1.0
    model.actuator_gainprm[:, 0] = KP * gain
    model.actuator_biasprm[:, 1] = -KP * gain
    model.actuator_biasprm[:, 2] = -KD * gain
    model.geom_friction[:, 0] = rng.uniform(0.4, 1.2) if profile == "dr" else 1.0
    delay = 4 if profile == "delay20" else 0
    frames = np.pad(x, ((0, 11), (0, 0)), mode="edge")
    roots = np.column_stack((frames[:, :3], [quat(r) for r in frames[:, 3:12]])).astype(np.float32)
    d, ref = mj.MjData(model), mj.MjData(model)
    ids = [model.body(n).id for n in TRACKED]
    d.qpos[:] = np.r_[roots[0], x[0, 18:47]]
    d.qvel[:] = np.r_[x[0, 12:15], x[0, 3:12].reshape(3, 3).T @ x[0, 15:18], x[0, 47:]]
    d.ctrl[:] = d.qpos[7:]
    prev = np.zeros(29)
    hist = np.empty((10, 101 if policy.party else 99), dtype=np.float32)
    values = []
    times = []
    targets = []
    saturated = 0
    stopped = False
    for t in range(len(x) - 1):
        rot = np.empty(9)
        mj.mju_quat2Mat(rot, d.qpos[3:7])
        inputs = policy.inputs(d, rot.reshape(3, 3), prev, frames, roots, t, hist)
        start = time.perf_counter_ns()
        prev = policy.run(inputs)
        times.append((time.perf_counter_ns() - start) * 1e-6)
        target = Q0 + SCALE * prev
        targets.append(target)
        if profile == "dr":
            delay = int(rng.integers(1, 5))
        for sub in range(4):
            if sub == delay:
                d.ctrl[:] = target
            mj.mj_step(model, d)
            saturated += np.count_nonzero(abs(d.actuator_force) >= LIMIT - 1e-6)
        d.ctrl[:] = target
        if any(w.number for w in d.warning) or not np.isfinite(d.qpos).all():
            raise ValueError("Invalid MuJoCo integration")
        row = x[t + 1]
        ref.qpos[:] = np.r_[roots[t + 1], row[18:47]]
        # mj_step leaves body transforms at the start of its last substep.
        mj.mj_kinematics(model, d)
        mj.mj_kinematics(model, ref)
        R = d.xmat[ids[0]].reshape(3, 3)
        rR = row[3:12].reshape(3, 3)
        actual = (d.xpos[ids] - d.qpos[:3]) @ heading(R)
        expected = (ref.xpos[ids] - row[:3]) @ heading(rR)
        pos = np.linalg.norm(actual - expected, axis=1).mean()
        joints = np.abs(d.qpos[7:] - row[18:47]).mean()
        drift = np.linalg.norm(d.qpos[:2] - row[:2])
        values.append([pos * 1000, np.degrees(joints), drift * 100])
        if failed(d.qpos[2], R[2, 2], row):
            stopped = True
            break
    pos, angle, drift = np.mean(values, axis=0)
    rate = np.diff(targets, axis=0) / DT
    return {
        "failed": stopped,
        "steps": len(values),
        "progress": len(values) / (len(x) - 1),
        "mpjpe_mm": pos,
        "joint_mae_deg": angle,
        "root_xy_cm": drift,
        "saturation": saturated / (4 * 29 * len(values)),
        "target_rate_rad_s": float(np.sqrt(np.mean(rate**2))) if rate.size else 0.0,
        "inference_p99_ms": float(np.percentile(times, 99)),
    }
