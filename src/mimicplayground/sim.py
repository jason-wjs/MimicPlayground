"""Independent, non-real-time CPU MuJoCo replay. No training framework imports."""

import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
import onnxruntime as ort

from .g1 import ARMATURE, JOINTS, KD, KP, LIMIT, Q0, SCALE, TRACKED, goal, heading
from .nabla import reference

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
        names = {i.name for i in self.session.get_inputs()}
        if names not in ({"history", "goal"}, {"history", "goal", "pose"}, {"history", "reference"}):
            raise ValueError(f"Unsupported ONNX inputs {names}")
        self.pose = "pose" in names
        self.residual = "reference" in names
        self.outputs = ["action", "residual"] if self.residual else ["action"]
        with np.load(Path(path).with_suffix(".check.npz"), allow_pickle=False) as checks:
            inputs = {k: checks[k] for k in names}
            batch = self.predict(inputs)
            single = [self.predict({k: x[i : i + 1] for k, x in inputs.items()}) for i in range(8)]
            self.parity = 0.0
            for j, name in enumerate(self.outputs):
                ref = checks[name]
                if ref.shape != (8, 29) or not np.isfinite(ref).all():
                    raise ValueError("Invalid parity fixture")
                for pred in (np.vstack([p[j] for p in single]), batch[j]):
                    np.testing.assert_allclose(pred, ref, atol=1e-4, rtol=1e-5)
                    self.parity = max(self.parity, float(np.max(abs(pred - ref))))

    def predict(self, inputs):
        outputs = self.session.run(self.outputs, inputs)
        for a in outputs:
            if a.shape != (len(inputs["history"]), 29) or not np.isfinite(a).all():
                raise ValueError("Invalid policy output")
        return outputs

    def run(self, inputs):
        return self.predict(inputs)[0]


class Episode:
    """One independent physics state. Only the ONNX forward pass is shared across clips."""

    def __init__(self, model, x, initial, clip_id, profile):
        if len(x) < 2 or x.shape[1] != 76 or not np.isfinite(x).all():
            raise ValueError("Invalid reference")
        self.clip_id = clip_id
        n = len(x) - 1
        self.x = np.pad(x, ((0, 9), (0, 0)), mode="edge")
        rng = np.random.default_rng([42, clip_id])
        gain = rng.uniform(0.85, 1.15, 29) if profile == "dr" else 1.0
        self.kp, self.kd = KP * gain, KD * gain
        self.friction = rng.uniform(0.4, 1.2) if profile == "dr" else 1.0
        self.delays = (
            rng.integers(1, 5, n) if profile == "dr" else np.full(n, 4 if profile == "delay20" else 0)
        )
        self.d = d = mj.MjData(model)
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = x[0, :3], quat(x[0, 3:12]), initial
        d.qvel[:3] = x[0, 12:15]
        d.qvel[3:6] = x[0, 3:12].reshape(3, 3).T @ x[0, 15:18]
        d.qvel[6:] = x[0, 47:]
        d.ctrl[:] = initial
        self.prev = np.zeros(29)
        self.hist = np.empty((10, 99), np.float32)
        self.targets = np.empty((n, 29))
        self.saturated = 0
        self.pos = np.empty((n, 14, 3))
        self.ref = np.empty_like(self.pos)
        self.rot = np.empty((n, 3, 3))
        self.q = np.empty((n, 29))
        self.feet = np.empty((n, 8, 3))

    def observe(self, t, pose):
        d = self.d
        rot = self.rot[t]
        mj.mju_quat2Mat(rot.ravel(), d.qpos[3:7])
        row = self.x[t]
        r_ref = row[3:12].reshape(3, 3)
        self.hist[:-1] = self.hist[1:]
        h = self.hist[-1]
        h[:29], h[29:58], h[58:61], h[61:64] = d.qpos[7:] - Q0, d.qvel[6:], d.qvel[3:6], -rot[2]
        h[64:93] = self.prev
        h[93:] = (rot.T @ r_ref)[:, :2].ravel()
        if t == 0:
            self.hist[:] = h
        if pose is not None:
            pose[:9], pose[9:18], pose[18:] = rot.ravel(), row[3:12], row[18:47]

    def step(self, t, model, ref, ids, feet, action, target):
        d = self.d
        self.prev = action
        self.targets[t] = target
        # Reapply clip-specific parameters on every switch of the shared model.
        model.actuator_gainprm[:, 0] = self.kp
        model.actuator_biasprm[:, 1] = -self.kp
        model.actuator_biasprm[:, 2] = -self.kd
        model.geom_friction[:, 0] = self.friction
        for sub in range(4):
            if sub == self.delays[t]:
                d.ctrl[:] = target
            mj.mj_step(model, d)
            self.saturated += np.count_nonzero(abs(d.actuator_force) >= LIMIT - 1e-6)
        d.ctrl[:] = target
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            raise ValueError(f"Invalid integration in clip {self.clip_id} at step {t}")
        # Sphere centers are sampled at the last force evaluation in each 20 ms interval.
        self.feet[t] = d.geom_xpos[feet]
        row = self.x[t + 1]
        ref.qpos[:3], ref.qpos[3:7], ref.qpos[7:] = row[:3], quat(row[3:12]), row[18:47]
        mj.mj_kinematics(model, d)
        mj.mj_kinematics(model, ref)
        self.pos[t], self.ref[t] = d.xpos[ids], ref.xpos[ids]
        self.rot[t] = d.xmat[ids[0]].reshape(3, 3)
        self.q[t] = d.qpos[7:]
        return failed(d.qpos[2], self.rot[t, 2, 2], row)

    def metrics(self, n, stopped):
        x = self.x[1 : n + 1]
        actual = (self.pos[:n] - self.pos[:n, :1]) @ heading(self.rot[:n])
        expected = (self.ref[:n] - x[:, None, :3]) @ heading(x[:, 3:12].reshape(n, 3, 3))
        local = np.linalg.norm(actual - expected, axis=2) * 1000
        rate = np.diff(self.targets[:n], axis=0) / DT
        contact = self.feet[:n, :, 2] <= 0.005
        sliding = np.diff(self.feet[:n, :, :2], axis=0)[contact[1:] & contact[:-1]]
        return {
            "failed": stopped,
            "steps": n,
            "progress": n / len(self.targets),
            "mpjpe_mm": local.mean(),
            "end_effector_mm": local[:, [3, 6, 10, 13]].mean(),
            "joint_mae_deg": np.degrees(np.abs(self.q[:n] - x[:, 18:47]).mean()),
            "root_xy_cm": np.linalg.norm(self.pos[:n, 0, :2] - x[:, :2], axis=1).mean() * 100,
            "saturation": self.saturated / (4 * 29 * n),
            "target_rate_rad_s": np.sqrt(np.mean(rate**2)) if rate.size else 0.0,
            "contact_pairs": len(sliding),
            "foot_slide_cm_s": np.linalg.norm(sliding, axis=1).mean() * 100 / DT if len(sliding) else None,
        }


def rollouts(model, policy, clips, profile, timings=None):
    if profile not in PROFILES or timings is not None and len(clips) != 1:
        raise ValueError("Invalid profile or batched latency measurement")
    active = [Episode(model, x, initial, i, profile) for i, x, initial in clips]
    ref = mj.MjData(model)
    ids = np.array([model.body(n).id for n in TRACKED])
    feet = np.flatnonzero(
        np.isin(model.geom_bodyid, ids[[3, 6]]) & (model.geom_type == mj.mjtGeom.mjGEOM_SPHERE)
    )
    if len(feet) != 8 or not np.allclose(model.geom_size[feet, 0], 0.005):
        raise ValueError("Unexpected foot contact model")
    results = {}
    t = 0
    while active:
        if timings is not None:
            start = time.perf_counter_ns()
        pose = np.empty((len(active), 47), np.float32) if policy.pose else None
        for i, ep in enumerate(active):
            ep.observe(t, None if pose is None else pose[i])
        inputs = {"history": np.stack([ep.hist for ep in active])}
        if getattr(policy, "residual", False):
            # Only the reference is new. Store raw residuals in history, delay the physical setpoints.
            inputs["reference"] = reference(np.stack([ep.x[t : t + 10] for ep in active]))
            actions, previous = policy.predict(inputs)
        else:
            inputs["goal"] = goal(np.stack([ep.x[t : t + 11] for ep in active]))
            if pose is not None:
                inputs["pose"] = pose
            actions = previous = policy.run(inputs)
        targets = Q0 + SCALE * actions
        if timings is not None:
            timings.append((time.perf_counter_ns() - start) * 1e-6)
        continuing = []
        for ep, action, target in zip(active, previous, targets, strict=True):
            stopped = ep.step(t, model, ref, ids, feet, action, target)
            if stopped or t + 1 == len(ep.targets):
                results[ep.clip_id] = ep.metrics(t + 1, stopped)
            else:
                continuing.append(ep)
        active = continuing
        t += 1
    return results
