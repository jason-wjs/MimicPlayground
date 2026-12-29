import mujoco as mj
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
        data = mj.MjData(mj.MjModel.from_xml_string("<mujoco/>"))

        def _apply_pd_and_step(self, *, step_idx):
            self.data.time += 0.02

        def reset(self, **kwargs):
            self.received = kwargs

        def eval_trajectory(self, ref, policy):
            self.reset()
            assert len(ref) == 4 and policy is None
            for t in range(len(ref)):
                self._apply_pd_and_step(step_idx=t)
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


@pytest.mark.parametrize("tick", [0, 2, 3])
@pytest.mark.parametrize("warn", ["BADQACC", "BADQPOS", "BADQVEL", "BADCTRL"])
def test_warning_before_a_later_good_step_is_still_terminal(tick, warn):
    class Eval:
        model = mj.MjModel.from_xml_string("<mujoco/>")
        data = mj.MjData(model)
        last_step_blowup = False

        def reset(self, **kwargs):
            mj.mj_resetData(self.model, self.data)
            self.ticks = []

        def _apply_pd_and_step(self, *, step_idx):
            self.ticks.append(step_idx)
            self.last_step_blowup = step_idx == tick and warn != "BADCTRL"
            if step_idx == tick:
                self.data.warning[getattr(mj.mjtWarning, "mjWARN_" + warn)].number += 1
                self.data.time = 0
            else:
                self.data.time += 0.02

        def eval_trajectory(self, ref, policy):
            self.reset()
            for t in range(len(ref)):
                self._apply_pd_and_step(step_idx=t)
            return result()

    e = Eval()
    row = simulate(e, None, points(4), np.zeros(36))
    assert row["numerical_stop"] == warn and row["fell"] is False
    assert row["completed_steps"] == tick and e.ticks == list(range(tick + 1))
    assert e._apply_pd_and_step == Eval._apply_pd_and_step.__get__(e)
    out = aggregate([row, result(), result(True)])
    assert out["completed"] == out["fell"] == out["numerical_stops"] == 1
    assert out["warning_counts"] == {warn: 1}
    assert out["completed_steps"] == 6 + tick
    assert out["complete_mean"]["wrist_pos_err_m"] == 0.04
    assert out["prefix_mean"]["wrist_pos_err_m"] == 0.08
    assert aggregate([row])["prefix_mean"] is None
    for change in (
        {"fell": True},
        {"completed_steps": 4},
        {"numerical_stop": "unknown"},
        {"max_tilt_deg": 0},
    ):
        with pytest.raises(ValueError):
            aggregate([row | change])


@pytest.mark.parametrize(
    "mode", ["normal", "initial", "short", "reset", "capacity", "multiple", "nonsequential"]
)
def test_mujoco_clock_and_non_policy_warnings_fail_closed(mode):
    class Control:
        model = mj.MjModel.from_xml_string(
            '<mujoco><option timestep="0.002"/><worldbody><body><joint type="hinge"/>'
            '<geom type="sphere" size="0.04"/></body></worldbody></mujoco>'
        )
        data = mj.MjData(model)
        last_step_blowup = False

        def reset(self, **kwargs):
            mj.mj_resetData(self.model, self.data)
            # A closed-chain reset can advance the clock before tracking starts.
            mj.mj_step(self.model, self.data, nstep=150)
            if mode == "initial":
                self.data.warning[mj.mjtWarning.mjWARN_BADQACC].number = 1

        def _apply_pd_and_step(self, *, step_idx):
            mj.mj_step(self.model, self.data, nstep=9 if mode == "short" else 10)
            if mode == "reset" and step_idx == 2:
                mj.mj_resetData(self.model, self.data)
            if mode == "capacity":
                self.data.warning[mj.mjtWarning.mjWARN_CONTACTFULL].number = 1
            if mode == "multiple":
                self.data.warning[mj.mjtWarning.mjWARN_BADQVEL].number = 2

        def eval_trajectory(self, ref, policy):
            self.reset()
            for i in range(len(ref)):
                self._apply_pd_and_step(step_idx=i + int(mode == "nonsequential"))
            return result()

    evaluator = Control()
    pose = np.zeros(36)
    if mode == "normal":
        assert simulate(evaluator, None, points(4), pose) == result()
        assert evaluator.data.time == pytest.approx(0.38)
    else:
        with pytest.raises(ValueError):
            simulate(evaluator, None, points(4), pose)
    assert evaluator.reset == Control.reset.__get__(evaluator)
    assert evaluator._apply_pd_and_step == Control._apply_pd_and_step.__get__(evaluator)
