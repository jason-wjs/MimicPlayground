from dataclasses import replace
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from mimicplayground import sim
from mimicplayground.data import examples
from mimicplayground.g1 import Q0
from mimicplayground.shared_cache import model_digest
from mimicplayground.terrain.metrics import score
from mimicplayground.terrain.physics import Course, point_speed, simulate
from mimicplayground.terrain.scenes import SCENES, build

XML = Path("external/MimicNow/data/g1_description/g1_29dof.xml")
pytestmark = pytest.mark.skipif(not XML.exists(), reason="MimicNow robot checkout needed")


class Actor:
    def __init__(self, kind="standard"):
        self.residual = kind == "residual"
        self.pose = kind == "pose"
        self.first = None

    def predict(self, inputs):
        self.first = self.first or {k: v.copy() for k, v in inputs.items()}
        assert len(inputs["history"]) == 1
        result = inputs["history"][:, -1, :29] * 0.05
        return [result] + ([result + 0.025] if self.residual else [])

    def run(self, inputs):
        return self.predict(inputs)[0]


@pytest.fixture(scope="module")
def flat():
    return Course(build(XML, SCENES["flat"]), SCENES["flat"])


@pytest.mark.parametrize("kind", ["standard", "pose", "residual"])
def test_scalar_flat_parity_and_translation_never_reach_the_reference(monkeypatch, flat, kind):
    x = next(examples())[1]
    clip = (19, x, Q0)
    expected = []
    step = sim.Episode.step

    def record(self, *args):
        stop = step(self, *args)
        expected.append(self.d.qpos.copy())
        return stop

    with monkeypatch.context() as test:
        test.setattr(sim.Episode, "step", record)
        original = sim.rollouts(flat.model, Actor(kind), [clip], "nominal")[19]
    before = model_digest(flat.model)
    p = Actor(kind)
    trace = simulate(flat, p, clip)
    assert before == model_digest(flat.model)
    np.testing.assert_array_equal(trace["qpos"], expected)
    result = score(trace, flat.scene, len(x) - 1)
    assert result["survived"] == (not original["failed"])
    assert result["stances"] > 0 and result["slip_cm_s"] > 0
    for k in ("steps", "mpjpe_mm", "joint_mae_deg", "root_xy_cm"):
        assert result[k] == pytest.approx(original[k], abs=1e-12)
    scene = replace(SCENES["flat"], start_z=0.3, end_z=0.3)
    # Compile a translated plane. Mutating geom_pos would leave MuJoCo's static BVH stale.
    add = sim.ET.SubElement

    def translated(root, tag, **kw):
        if kw.get("name") == "floor":
            kw["pos"] = f"0 0 {scene.start_z}"
        return add(root, tag, **kw)

    with monkeypatch.context() as test:
        test.setattr(sim.ET, "SubElement", translated)
        model = build(XML, SCENES["flat"])
    q = Actor(kind)
    raised = simulate(Course(model, scene), q, clip)
    raised["qpos"][:, 2] -= 0.3
    np.testing.assert_allclose(raised["qpos"], expected, rtol=0, atol=1e-9)
    np.testing.assert_allclose(raised["force"], trace["force"], rtol=0, atol=1e-6)
    assert p.first.keys() == q.first.keys()
    for k in p.first:
        np.testing.assert_array_equal(p.first[k], q.first[k])


def test_spawn_rejects_deep_contact_and_suspension(flat):
    x = next(examples())[1].copy()
    assert flat.spawn(x[0], Q0) is None
    x[0, 2] -= 0.04
    assert flat.spawn(x[0], Q0) == "penetration"
    x[0, 2] += 0.12
    assert flat.spawn(x[0], Q0) == "airborne"


def test_descending_platform_measures_real_loaded_surfaces():
    scene = SCENES["down-2"]
    rig = Course(build(XML, scene), scene)
    x = next(examples())[1]
    assert rig.spawn(x[0], Q0) is None
    a = simulate(rig, Actor(), (0, x, Q0))
    mask = a["force"].sum(axis=-1) >= 20
    assert mask.any()
    assert np.allclose(a["height"][mask], 0.30)
    assert not a["obstacle"].any()
    assert not a["landing"].any()
    assert score(a, scene, len(x) - 1)["reason"] != "pass"


def test_tangential_point_velocity_matches_independent_jacobian(flat):
    m = flat.model
    d = mj.MjData(m)
    d.qpos[7:] = Q0
    d.qvel[:] = np.random.default_rng(42).normal(size=m.nv)
    mj.mj_forward(m, d)
    body = m.body("left_ankle_roll_link").id
    point = d.xpos[body] + [0.06, -0.02, -0.035]
    normal = np.array([0.6, 0, 0.8])
    jac = np.empty((3, m.nv))
    mj.mj_jac(m, d, jac, None, point, body)
    v = jac @ d.qvel
    expected = np.linalg.norm(v - (v @ normal) * normal)
    assert point_speed(m, d, body, point, normal) == pytest.approx(expected, abs=1e-12)
