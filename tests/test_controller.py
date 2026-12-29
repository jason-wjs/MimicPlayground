"""The simulator-independent G1 controller must match the pinned observer."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest

from mimicplayground import g1, nabla, sim
from mimicplayground.controller import G1Controller


class Probe:
    """Distinct outputs expose accidental feedback of targets or residuals."""

    def __init__(self, kind="standard"):
        self.pose = kind == "pose"
        self.residual = kind == "residual"
        self.outputs = ["action", "residual"] if self.residual else ["action"]
        self.calls = []

    def predict(self, inputs):
        self.calls.append({k: v.copy() for k, v in inputs.items()})
        first = inputs["history"][:, -1, :29]
        return [first + 0.125] + ([first - 0.25] if self.residual else [])


def samples(n=19):
    rng = np.random.default_rng(27)
    ref = rng.normal(size=(n, 76)).astype(np.float32)
    for frame in ref:
        quat = rng.normal(size=4)
        frame[3:12] = matrix(quat / np.linalg.norm(quat)).ravel()
    sensors = []
    for _ in range(n - 1):
        q = rng.normal(size=36)
        q[3:7] /= np.linalg.norm(q[3:7])
        sensors.append(SimpleNamespace(qpos=q, qvel=rng.normal(size=35)))
    return ref, sensors


def matrix(quat):
    r = np.empty(9)
    mj.mju_quat2Mat(r, quat)
    return r.reshape(3, 3)


def reading(data, frames, order=slice(None)):
    return {
        "q": data.qpos[7:][order],
        "dq": data.qvel[6:][order],
        "rotation": matrix(data.qpos[3:7]),
        "omega": data.qvel[3:6],
        "frames": frames,
    }


@pytest.mark.parametrize("kind", ["standard", "pose", "residual"])
@pytest.mark.parametrize("permuted", [True, False])
def test_single_controller_matches_scalar_observer_through_reset_rollover_and_last_frame(kind, permuted):
    ref, sensors = samples()
    order = np.random.default_rng(7).permutation(29) if permuted else np.arange(29)
    policy = Probe(kind)
    actor = G1Controller(policy, joints=[g1.JOINTS[i] for i in order])
    # Use the actual frozen observer with a synthetic sensor stream.
    oracle = SimpleNamespace(
        x=np.pad(ref, ((0, 9), (0, 0)), mode="edge"),
        hist=np.empty((10, 99), np.float32),
        rot=np.empty((len(ref), 3, 3)),
        prev=np.zeros(29),
    )
    for t, obs in enumerate(sensors):
        oracle.d = obs
        pose = np.empty(47, np.float32) if policy.pose else None
        sim.Episode.observe(oracle, t, pose)
        expected = {"history": oracle.hist[None]}
        if policy.residual:
            expected["reference"] = nabla.reference(oracle.x[None, t : t + 10])
        else:
            expected["goal"] = g1.goal(oracle.x[None, t : t + 11])
            if pose is not None:
                expected["pose"] = pose[None]
        result = actor.step(**reading(obs, ref[t : t + 11], order))
        assert policy.calls[-1].keys() == expected.keys()
        for name, wanted in expected.items():
            np.testing.assert_array_equal(policy.calls[-1][name], wanted, strict=True)
        action = oracle.hist[-1, :29] + 0.125
        oracle.prev = oracle.hist[-1, :29].copy() - 0.25 if policy.residual else action
        np.testing.assert_array_equal(result, (g1.Q0 + g1.SCALE * action)[order])
        result.fill(19)
    actor.reset()
    actor.step(**reading(sensors[0], ref[:11], order))
    for k in expected:
        np.testing.assert_array_equal(policy.calls[-1][k], policy.calls[0][k])


@pytest.mark.parametrize("joints", [g1.JOINTS[:-1], [*g1.JOINTS[:-1], g1.JOINTS[0]], ["bad"] * 29])
def test_joint_map_must_be_an_exact_permutation(joints):
    with pytest.raises(ValueError):
        G1Controller(Probe(), joints=joints)


@pytest.mark.parametrize(
    "field,value",
    [
        ("q", np.zeros(30)),
        ("dq", np.full(29, np.inf)),
        ("omega", np.array([0.0, np.nan, 0.0])),
        ("rotation", np.diag([1.0, -1.0, 1.0])),
        ("rotation", np.ones((3, 3))),
        ("frames", np.zeros((1, 76))),
        ("frames", np.zeros((12, 76))),
        ("frames", np.zeros((11, 76))),
    ],
)
def test_rejects_malformed_samples_before_inference(field, value):
    policy = Probe()
    ref, sensors = samples()
    with pytest.raises(ValueError):
        G1Controller(policy).step(**(reading(sensors[0], ref[:11]) | {field: value}))
    assert not policy.calls


@pytest.mark.parametrize("kind", ["standard", "residual"])
def test_failed_prediction_does_not_consume_a_timestep(kind, monkeypatch):
    ref, sensors = samples()
    policy = Probe(kind)
    actor = G1Controller(policy)
    actor.step(**reading(sensors[0], ref[:11]))
    inputs = reading(sensors[1], ref[1:12])

    def fail(data):
        policy.calls.append({k: v.copy() for k, v in data.items()})
        raise RuntimeError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(policy, "predict", fail)
        with pytest.raises(RuntimeError, match="interrupted"):
            actor.step(**inputs)
    actor.step(**inputs)
    np.testing.assert_array_equal(policy.calls[-1]["history"], policy.calls[-2]["history"])


@pytest.fixture(scope="module")
def model():
    xml = Path("external/MimicNow/data/g1_description/g1_29dof.xml")
    if not xml.exists():
        pytest.skip("Requires the checked-out G1 XML")
    return sim.build_model(xml)


@pytest.mark.parametrize("kind", ["standard", "pose", "residual"])
def test_two_mujoco_episodes_agree_on_all_steps_after_sensor_reordering(model, kind):
    from mimicplayground.controller_check import check
    from mimicplayground.replay_benchmark import synthetic

    # Use short moving clips with fewer than eleven frames remaining at the end.
    clips = [(i, x[:16], initial) for i, x, initial in synthetic(4)]
    summary = check(model, Probe(kind), clips)
    assert set(summary) == set(sim.PROFILES)
    for profile in summary.values():
        assert profile["clips"] == 4
        assert profile["steps"] == 60
        assert profile["failed"] == 0


def test_check_detects_inconsistent_targets(model, monkeypatch):
    from mimicplayground.controller_check import check
    from mimicplayground.replay_benchmark import synthetic

    original = G1Controller.step
    monkeypatch.setattr(G1Controller, "step", lambda self, **kw: original(self, **kw) + 1e-7)
    with pytest.raises(ValueError, match="target"):
        check(model, Probe(), synthetic(4))


def test_cli_requires_explicit_input_source(monkeypatch, capsys):
    from mimicplayground import cli, controller_check

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["mplay", "check-controller", "actor.onnx", *args])
        cli.main()

    def fake(policy, xml, store):
        assert policy == Path("actor.onnx") and xml.name == "g1_29dof.xml"
        return {"quick": store == Path("store")}

    monkeypatch.setattr(controller_check, "report", fake)
    with pytest.raises(SystemExit):
        run()
    with pytest.raises(SystemExit):
        run("--store", "store", "--smoke")
    run("--smoke")
    assert json.loads(capsys.readouterr().out) == {"quick": False}
    run("--store", "store")
    assert json.loads(capsys.readouterr().out) == {"quick": True}


def test_onnx_factory_requires_verified_policy(monkeypatch):
    policy = Probe("pose")
    monkeypatch.setattr(sim, "Policy", lambda path: policy if path == "trusted" else None)
    ref, sensors = samples()
    actor = G1Controller.from_onnx("trusted")
    actor.step(**reading(sensors[0], ref[:11]))
    assert policy.calls[0]["pose"].shape == (1, 47)
