import numpy as np
import pytest

from mimicplayground.paired_replay import aggregate, set_duration, simulate


def points(n=2):
    kp = np.zeros((n, 6, 7), np.float32)
    kp[..., 3] = 1
    kp[..., 0] = np.arange(n)[:, None]
    return kp


def test_shared_phase_short_arc_and_stationary_rotations():
    x = points()
    x[1, :, 3:] = [-np.sqrt(0.5), 0, 0, -np.sqrt(0.5)]
    y = set_duration(x, 5)
    assert y.dtype == np.float32 and y.shape == (5, 6, 7)
    assert np.allclose(y[:, :, 0], np.linspace(0, 1, 5)[:, None])
    assert np.allclose(y[2, :, 3:], [np.cos(np.pi / 8), 0, 0, np.sin(np.pi / 8)])
    assert np.allclose(np.linalg.norm(y[:, :, 3:], axis=-1), 1)
    x = points(9)
    x[1::2, :, 3] *= -1
    assert np.array_equal(set_duration(x, 9), x)
    assert np.array_equal(set_duration(x, 4)[..., 3], np.ones((4, 6)))
    assert set_duration(x, 3)[-1, 0, 0] == 8
    with pytest.raises(ValueError):
        set_duration(x, 1)
    x[5, 2, 3] = 0
    with pytest.raises(ValueError):
        set_duration(x, 20)


def result(fell=False):
    return {
        "total_steps": 4,
        "completed_steps": 2 if fell else 4,
        "fell": fell,
        "completion_ratio": 0.5 if fell else 1,
        "max_tilt_deg": 20.0,
        "pelvis_pos_err_m": 0.15,
        "torso_ori_err_deg": 3.0,
        "wrist_pos_err_m": 0.12 if fell else 0.04,
        "ankle_pos_err_m": 0.08,
        "foot_slip_mps": 0.11,
        "torque_sat_ratio": 0.005,
    }


def test_metrics_separate_early_stops_and_full_traces():
    records = [result(), result(True)]
    out = aggregate(records)
    assert out["completed"] == 1 and out["fell"] == 1
    assert out["step_fraction"] == 0.75 and out["completed_steps"] == 6
    assert out["complete_mean"]["wrist_pos_err_m"] == 0.04
    assert out["prefix_mean"]["wrist_pos_err_m"] == 0.08
    assert aggregate([records[1]])["complete_mean"] is None
    for change in (
        {"fell": True},
        {"completed_steps": 0},
        {"total_steps": -1},
        {"completion_ratio": 0.45},
        {"torque_sat_ratio": 1.3},
        {"foot_slip_mps": float("nan")},
        {"pelvis_pos_err_m": -0.2},
    ):
        with pytest.raises(ValueError):
            aggregate([result() | change])


def test_native_evaluation_starts_in_motion_pose_and_clears_state():
    class Eval:
        last_step_blowup = False

        def reset(self, **kwargs):
            self.received = kwargs

        def eval_trajectory(self, ref, policy):
            self.reset()
            assert len(ref) == 4 and policy is None
            return result()

    init = np.arange(36, dtype=np.float32)
    e = Eval()
    assert simulate(e, None, points(4), init) == result()
    assert np.array_equal(e.received["joint_pos"], init[7:])
    assert np.array_equal(e.received["root_pos"], init[:3])
    assert np.array_equal(e.received["root_quat"], init[3:7])
    e.reset()
    assert not e.received
    e.last_step_blowup = True
    with pytest.raises(ValueError):
        simulate(e, None, points(4), init)
    e.reset()
    assert not e.received
