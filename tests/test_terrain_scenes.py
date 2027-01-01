"""Check the actual collision surfaces, including both sides of each riser."""

from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from mimicplayground import sim
from mimicplayground.data import examples
from mimicplayground.g1 import goal
from mimicplayground.nabla import reference
from mimicplayground.shared_cache import model_digest
from mimicplayground.terrain.scenes import SCENES, align, build, elevation

XML = Path("external/MimicNow/data/g1_description/g1_29dof.xml")
robot = pytest.mark.skipif(not XML.exists(), reason="MimicNow robot checkout needed")


def test_scene_identity_and_seed_are_explicit():
    assert len(SCENES) == 13
    assert [scene for scene in SCENES if SCENES[scene].panel == "core"] == [
        "flat",
        "slope-1",
        "slope-2",
        "up-1",
        "up-2",
        "down-1",
        "down-2",
        "platform-1",
        "platform-2",
    ]
    assert len({s.digest for s in SCENES.values()}) == len(SCENES)


def test_align_preserves_local_goals_and_both_world_velocity_vectors():
    x = next(examples())[1][:11].copy()
    x[:, 0] = 7
    x[:, 1] = np.linspace(0, 4, len(x))
    x[:, 12:18] = [0, 2, 3, 1, 0, 5]
    x[:, 3:12] = [0, -1, 0, 1, 0, 0, 0, 0, 1]
    out = align(x)
    np.testing.assert_allclose(out[:, 0], x[:, 1])
    np.testing.assert_allclose(out[:, 1], 0, atol=1e-7)
    np.testing.assert_array_equal(out[:, 2], x[:, 2])
    np.testing.assert_allclose(out[0, 12:18], [2, 0, 3, 0, -1, 5], atol=1e-7)
    np.testing.assert_allclose(goal(out[None]), goal(x[None]), atol=1e-6)
    np.testing.assert_allclose(reference(out[None, :10]), reference(x[None, :10]), atol=1e-6)
    assert out.dtype == x.dtype and x[0, 0] == 7
    with pytest.raises(ValueError, match="direction"):
        align(x[:1])


@robot
@pytest.mark.parametrize("key", SCENES)
def test_profile_matches_compiled_geometry_and_preserves_actuators(key):
    scene = SCENES[key]
    model = build(XML, scene)
    flat = sim.build_model(XML)
    for field in ("actuator_gainprm", "actuator_biasprm", "actuator_forcerange", "dof_armature", "body_mass"):
        np.testing.assert_array_equal(getattr(model, field), getattr(flat, field))
    d = mj.MjData(model)
    mj.mj_forward(model, d)
    h = lambda x: elevation(model, d, x, 0.0)
    assert h(0) == pytest.approx(scene.start_z)
    assert h(0.84) == pytest.approx(scene.start_z)
    assert h(2.1) == pytest.approx(scene.end_z)
    assert h(12.0) == pytest.approx(scene.end_z)
    assert elevation(model, d, 1.05, 1.5) == 0
    if key == "flat":
        assert model_digest(flat) == model_digest(model)
    elif scene.family in ("up", "down"):
        heights = np.array([h(x) for x in (0.84, 0.86, 1.16, 1.18, 1.48, 1.50)])
        np.testing.assert_allclose(heights, np.linspace(scene.start_z, scene.end_z, 4)[[0, 1, 1, 2, 2, 3]])
    elif scene.family == "slope":
        assert h(1.33) == pytest.approx(scene.end_z / 2)
        assert h(1.809) < scene.end_z
    elif scene.family == "boxes":
        assert 0 < h(1.1) < h(1.6)
        assert h(1.2) == 0
    elif scene.family == "rough":
        assert 0 < h(1.33) < 0.1
    else:
        assert h(0.86) == pytest.approx(scene.end_z)
