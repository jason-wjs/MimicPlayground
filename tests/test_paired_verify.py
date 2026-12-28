import io
import json

import numpy as np
import pytest

from mimicplayground.robots import robot


def sample(name="h2"):
    r = robot(name)
    row = {
        "motion": "x/m.npz",
        "source_motion": "original",
        "subset": "100style",
        "frames": 7,
        "src_frame_start": 15,
        "src_frame_end": 23,
        "fps": 30.0,
    }
    meta = {
        "binding_sha256": r.binding_sha256,
        "source_motion": row["source_motion"],
        "subset": row["subset"],
        "rel_path": row["motion"],
        "start_frame": 15,
        "end_frame": 23,
    }
    names = [r.free_joint, *r.locked, *r.joints]
    x = np.zeros((7, len(names) + 6), np.float32)
    x[:, 3] = 1
    x[:, 7:] = np.arange(len(names) - 1)
    return r, row, x, names, meta


def encoded(x, names, meta):
    data = io.BytesIO()
    np.savez(data, qpos=x, joint_names=names, fps=30.0, s0_meta=json.dumps(meta))
    return data.getvalue()


def test_trajectory_evidence_is_bound_to_cross_robot_key():
    from mimicplayground.paired_verify import verify_trajectory

    r, row, x, names, meta = sample()
    pose, record = verify_trajectory(encoded(x, names, meta), row, r)
    assert pose.shape == (7, 36) and pose[0, 7] == 2 and record["quat_norm_error"] == 0
    for diff in (
        {"binding_sha256": "bad"},
        {"end_frame": 22},
        {"rel_path": "different"},
        {"subset": "other"},
    ):
        with pytest.raises(ValueError, match="binding|metadata"):
            verify_trajectory(encoded(x, names, meta | diff), row, r)
    for i, value in ((0, np.inf), (3, 0), (9, np.nan)):
        error = x.copy()
        error[1, i] = value
        with pytest.raises(ValueError, match="state|quaternion"):
            verify_trajectory(encoded(error, names, meta), row, r)


def test_distinct_heldout_ids_with_identical_content_are_detected():
    from mimicplayground.paired_verify import leakage

    train = [{"pose_sha256": "a"}, {"pose_sha256": "a"}, {"pose_sha256": "b"}]
    held = [{"pose_sha256": "c"}, {"pose_sha256": "c"}]
    result = leakage(train, held)
    assert result["unique_train"] == 2 and result["unique_heldout"] == 1 and result["overlap"] == 0
    with pytest.raises(ValueError, match="overlap"):
        leakage(train, held + [train[1]])
