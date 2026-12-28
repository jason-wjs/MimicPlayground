
import numpy as np
import pytest

from mimicplayground.g1 import JOINTS


def test_named_morphologies_keep_different_ankles_and_joint_orders():
    from mimicplayground.robots import ROBOTS, robot

    g1, h2, a3 = [robot(k) for k in ("g1", "h2", "a3")]
    assert len(ROBOTS) == 3 and tuple(JOINTS) == g1.joints
    assert len({r.protocol for r in ROBOTS}) == 3
    assert h2.joints[4:6] == ("left_ankle_roll_joint", "left_ankle_pitch_joint")
    assert a3.joints[0] == "waist_yaw_joint" and a3.joints[17] == "left_hip_pitch_joint"
    assert h2.sparse5[-1] == "right_ankle_pitch_link"
    assert a3.closed_chain and not h2.closed_chain
    with pytest.raises(ValueError, match="robot"):
        robot("unknown")


@pytest.mark.parametrize(
    "name,extra",
    [
        ("h2", ("head_pitch_joint", "head_yaw_joint")),
        ("agibot_a3", ("head_yaw_joint", "ultra_head_pitch_joint")),
    ],
)
def test_project_by_name_ignores_only_known_neck_joints(name, extra):
    from mimicplayground.robots import robot

    r = robot(name)
    names = (r.free_joint, *extra, *reversed(JOINTS))
    source = np.arange(38, dtype=np.float32)[None].repeat(3, axis=0)
    projected = r.project(source, names)
    assert projected.shape == (3, 36)
    np.testing.assert_array_equal(projected[:, :7], source[:, :7])
    for i, j in enumerate(r.joints):
        np.testing.assert_array_equal(projected[:, 7 + i], source[:, names.index(j) + 6])
    with pytest.raises(ValueError, match="joint"):
        r.project(source, (names[0], "other", *names[2:]))
    with pytest.raises(ValueError, match="joint"):
        r.project(source, (*names[:-1], names[-2]))
    with pytest.raises(ValueError, match="shape"):
        r.project(source[:, :-1], names)


def test_asset_config_is_versioned(tmp_path):
    from mimicplayground.robots import robot

    h = robot("h2")
    model = tmp_path / h.name / "robot.yaml"
    model.parent.mkdir()
    model.write_text("name: unitree_h2")
    with pytest.raises(ValueError, match="checksum"):
        h.verify(tmp_path)
