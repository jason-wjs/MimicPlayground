from dataclasses import replace

import mujoco as mj
import numpy as np
import pytest

from mimicplayground.data import sha
from mimicplayground.evaluate import save
from mimicplayground.paired import HELDOUT_SHA
from mimicplayground.paired_goals import forward, load
from mimicplayground.robots import robot


def template(r):
    # Use a permuted MJCF with exactly the same named hinges and six tracked frames.
    joints = "".join(
        f'<body name="{b}" pos="0 0 0.1"><joint name="{j}" axis="1 0 0"/>'
        '<geom type="sphere" size="0.01"/></body>'
        for i, j in enumerate(reversed(r.joints))
        for b in [r.sparse5[i + 1] if i < 5 else f"part_{i}"]
    )
    return mj.MjModel.from_xml_string(
        f'<mujoco><worldbody><body name="{r.sparse5[0]}"><freejoint/>'
        f'<geom type="sphere" size="0.1"/>{joints}</body></worldbody></mujoco>'
    )


@pytest.mark.parametrize("name", ("g1", "h2", "a3"))
def test_sparse_targets_obey_named_joint_order(name):
    r = robot(name)
    model = template(r)
    x = np.zeros((4, 36), np.float32)
    x[:, 2], x[:, 3] = 0.74, 1
    x[1, -1] = 0.4
    ref = forward(model, r, x)
    assert ref.shape == (4, 6, 7) and ref.dtype == np.float32
    assert np.allclose(ref[:, 0], x[:, :7])
    assert np.allclose(ref[1, 1, 3:], [np.cos(0.2), np.sin(0.2), 0, 0])
    assert np.allclose(ref[:, 2:, 3], 1)
    with pytest.raises(ValueError):
        forward(model, replace(r, joints=("missing", *r.joints[1:])), x)
    with pytest.raises(ValueError):
        forward(model, replace(r, sparse5=(*r.sparse5[:-1], "missing")), x)


def test_cache_is_specific_to_robot_source_and_binding(tmp_path):
    model = robot("h2")
    xy = np.zeros((296, 36), np.float32)
    xy[:, 3] = 1
    kp = np.zeros((592, 6, 7), np.float32)
    kp[:, :, 3] = 1
    path = tmp_path / "goals.npz"
    np.savez(path, keypoints=kp, initial=xy, offsets=np.arange(297) * 2)
    stamp = {
        "protocol": model.protocol,
        "source_sha256": HELDOUT_SHA,
        "spec_sha256": model.spec_sha256,
        "goals_sha256": sha(path),
        "frames": 592,
        "clips": 296,
    }
    save(tmp_path / "goals.json", stamp)
    actual, pos, offsets, targets = load(tmp_path, model)
    assert actual == stamp
    assert np.array_equal(offsets, np.arange(297) * 2)
    assert np.array_equal(pos, xy) and np.array_equal(targets, kp)
    with pytest.raises(ValueError):
        load(tmp_path, robot("g1"))
    for key in ("source_sha256", "spec_sha256", "goals_sha256", "protocol"):
        save(tmp_path / "goals.json", stamp | {key: "changed"})
        with pytest.raises(ValueError):
            load(tmp_path, model)
    for value in (np.nan, 0.0):
        kp[0, 5, 3] = value
        np.savez(path, keypoints=kp, initial=xy, offsets=np.arange(297) * 2)
        save(tmp_path / "goals.json", stamp | {"goals_sha256": sha(path)})
        with pytest.raises(ValueError):
            load(tmp_path, model)
