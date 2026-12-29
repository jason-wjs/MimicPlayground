"""Compare the offline controller and scalar CPU MuJoCo from identical initial states."""

import mujoco as mj
import numpy as np
import onnxruntime as ort

from . import g1, sim
from .controller import G1Controller
from .data import sha
from .evaluate import selection
from .replay_benchmark import synthetic


def _same(a, b, name):
    if a.dtype != b.dtype or not np.array_equal(a, b):
        raise ValueError(f"Controller mismatch in {name}")


class _Tap:
    """Keep only one decision in memory for the side-by-side check."""

    def __init__(self, policy):
        self.policy = policy
        self.pose, self.residual = policy.pose, policy.residual

    def predict(self, inputs):
        self.inputs = inputs
        self.results = self.policy.predict(inputs)
        return self.results


class _Check:
    """A policy for the frozen replay loop with a second, independent physics state."""

    def __init__(self, model, policy):
        self.model = model
        self.tap = _Tap(policy)
        self.pose, self.residual = policy.pose, policy.residual
        self.actor = G1Controller(self.tap, joints=reversed(g1.JOINTS))
        self.ids = np.array([model.body(n).id for n in g1.TRACKED])
        self.feet = np.flatnonzero(
            np.isin(model.geom_bodyid, self.ids[[3, 6]]) & (model.geom_type == mj.mjtGeom.mjGEOM_SPHERE)
        )
        self.ref = mj.MjData(model)

    def run(self, inputs):
        return self.predict(inputs)[0]

    def predict(self, inputs):
        if self.stopped or self.t >= len(self.frames) - 1:
            raise ValueError("Controller terminated before the scalar replay")
        d = self.episode.d
        rot = np.empty((3, 3))
        mj.mju_quat2Mat(rot.ravel(), d.qpos[3:7])
        target = self.actor.step(
            q=d.qpos[7:][::-1],
            dq=d.qvel[6:][::-1],
            rotation=rot,
            omega=d.qvel[3:6],
            frames=self.frames[self.t : self.t + 11],
        )[::-1]
        if inputs.keys() != self.tap.inputs.keys():
            raise ValueError("Controller input names differ")
        for key, value in inputs.items():
            _same(value, self.tap.inputs[key], key)
        expected = self.tap.policy.predict(inputs)
        for a, b in zip(expected, self.tap.results, strict=True):
            _same(a, b, "policy output")
        _same(g1.Q0 + g1.SCALE * expected[0][0], target, "target")
        self.stopped = self.episode.step(
            self.t, self.model, self.ref, self.ids, self.feet, self.tap.results[-1][0], target
        )
        self.t += 1
        return expected

    def replay(self, clip, profile):
        i, self.frames, initial = clip
        self.episode = sim.Episode(self.model, self.frames, initial, i, profile)
        self.actor.reset()
        self.t, self.stopped = 0, False
        original = sim.rollouts(self.model, self, [clip], profile)[i]
        if original != self.episode.metrics(self.t, self.stopped):
            raise ValueError("Controller replay outcomes differ")
        return original


def check(model, policy, clips):
    if not clips or len({c[0] for c in clips}) != len(clips):
        raise ValueError("Choose distinct clips for the controller check")
    runner = _Check(model, policy)
    result = {}
    for profile in sim.PROFILES:
        rows = [runner.replay(clip, profile) for clip in clips]
        result[profile] = {
            "clips": len(rows),
            "steps": sum(r["steps"] for r in rows),
            "failed": sum(bool(r["failed"]) for r in rows),
        }
    return result


def report(path, xml, store=None):
    policy = sim.Policy(path)
    if store is None:
        identity = {"scope": "smoke", "states": "synthetic-v1", "init": "raw"}
        clips = synthetic(4)
    else:
        identity, bounds = selection(store, "quick", False)
        states = np.load(store / "states.npy", mmap_mode="r", allow_pickle=False)
        clips = [(i, states[lo:hi], initial) for i, lo, hi, initial in bounds]
    return {
        "schema": "g1-offline-controller-v1",
        "diagnostic_only": True,
        "selection": identity,
        "policy_sha256": sha(path),
        "check_sha256": sha(path.with_suffix(".check.npz")),
        "xml_sha256": sha(xml),
        "interface": "residual" if policy.residual else "pose" if policy.pose else "standard",
        "mujoco": mj.__version__,
        "ort": ort.__version__,
        "profiles": check(sim.build_model(xml), policy, clips),
    }
