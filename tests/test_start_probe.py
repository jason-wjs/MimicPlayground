"""A full-store diagnostic with matched sources, no discovery overlap and an intact goal horizon."""

from pathlib import Path

import numpy as np
import pytest

from mimicplayground import start_probe as probe

XML = Path("external/MimicNow/data/g1_description/g1_29dof.xml")


def make(rows):
    motions, x = [], np.zeros((len(rows), 76), dtype=np.float32)
    for i, (name, start, stop, z, v) in enumerate(rows):
        motions.append(
            {
                "source_sha256": name,
                "source_interval": [start, stop],
                "subset": "motion_decode",
                "resampled_frames": 110,
            }
        )
        x[i, 2], x[i, 13] = z, v
    return motions, x


def test_pair_by_recording_with_strict_gap_and_predeclared_ties():
    m, x = make(
        [
            ("a", 1, 100, 0.5, 0.01),
            ("a", 100, 200, 0.8, 0.01),  # touches the low segment
            ("a", 201, 300, 0.8, 0.03),
            ("a", 301, 400, 0.8, 0.02),
            ("a", 401, 500, 0.8, 0.02),
            ("b", 1, 100, 0.4, 0.03),
            ("b", 110, 280, 0.75, 0.03),
            ("c", 1, 100, 0.5, 0.015),
            ("c", 101, 202, 0.81, 0.015),
        ]
    )
    assert probe.pair_ids(m, x, {7}) == [(0, 3), (5, 6)]
    assert probe.pair_ids(m, x, {2, 6}) == [(7, 8)]


@pytest.mark.parametrize("case", ["speed", "band", "middle", "frames", "subset", "source", "discovery"])
def test_ineligible_partner_is_skipped(case):
    m, x = make([("a", 0, 100, 0.45, 0.01), ("a", 111, 200, 0.8, 0.02)])
    if case == "speed":
        x[0, 12:15] = 0.03
    if case == "band":
        x[1, 2] = 0.86
    if case == "middle":
        x[0, 2] = 0.60
    if case == "frames":
        m[1]["resampled_frames"] = 109
    if case == "subset":
        m[0]["subset"] = "100style"
    if case == "source":
        m[1]["source_sha256"] = "other"
    assert probe.pair_ids(m, x, {0} if case == "discovery" else set()) == []


def test_horizon_and_pair_outcomes_do_not_count_tail_failures():
    # Non-failures and failures after step 100 count as surviving this probe.
    times = np.array([[25, 108], [1, 100], [51, 10], [101, 110], [110, 32]])
    assert probe.outcomes(times, 100) == {"low_only": 1, "reference_only": 1, "both": 2, "neither": 1}
    assert probe.outcomes(times, 25) == {"low_only": 2, "reference_only": 1, "both": 0, "neither": 2}
    assert probe.outcomes(times, 50) == {"low_only": 2, "reference_only": 2, "both": 0, "neither": 1}


def test_seed_intersection_compares_the_same_recordings():
    trials = {
        1: np.array([[1, 109], [19, 40], [15, 110]]),
        2: np.array([[1, 1], [101, 40], [15, 110]]),
        3: np.array([[1, 109], [25, 40], [15, 110]]),
    }
    result = probe.consistency(trials)
    assert result["100"] == {"low": 2, "reference": 1, "low_only": 1, "reference_only": 0}
    assert result["25"] == {"low": 2, "reference": 0, "low_only": 1, "reference_only": 0}
    with pytest.raises(ValueError):
        probe.consistency({0: trials[1], 1: trials[2], 2: trials[3]})
    trials[2] = trials[2][:-1]
    with pytest.raises(ValueError):
        probe.consistency(trials)


def test_truncation_preserves_goal_lookahead_and_input_states():
    bounds = [(i, i * 500, i * 500 + 300, object()) for i in range(4)]
    clipped = probe.prefixes([(3, 1), (0, 2)], bounds)
    assert [row[0] for row in clipped] == [3, 1, 0, 2]
    for i, start, end, initial in clipped:
        assert end - start == 110 and end > start + 99 + 10
        assert initial is bounds[i][3]
    bounds[0] = (0, 0, 109, None)
    with pytest.raises(ValueError):
        probe.prefixes([(0, 2)], bounds)
    with pytest.raises(ValueError):
        probe.prefixes([(3, 1), (2, 3)], bounds)


def test_failures_are_aligned_to_source_pairs_not_replay_order():
    def sample(k, failed):
        return {"nominal": {"steps": k, "progress": k / 109, "failed": failed}}

    rows = {0: sample(109, False), 1: sample(20, True), 2: sample(100, True), 3: sample(101, True)}
    pairs = [(3, 0), (2, 1)]
    assert probe.failure_steps(pairs, rows).tolist() == [[101, 110], [100, 20]]
    rows[3] = sample(30, False)
    with pytest.raises(ValueError):
        probe.failure_steps(pairs, rows)
    del rows[3]
    with pytest.raises(ValueError):
        probe.failure_steps(pairs, rows)


@pytest.mark.skipif(not XML.exists(), reason="fetch pinned G1 model first")
def test_real_simulator_supplies_unchanged_goals_and_history_through_step_100(monkeypatch):
    from mimicplayground import data, sim

    # Let this deliberately passive controller fall through the sensor check.
    # Only the horizon and input construction are under test.
    monkeypatch.setattr(sim, "failed", lambda *_: False)
    frames = np.repeat(next(data.examples())[1][:1], 130, axis=0)
    frames[:, 18] += np.arange(len(frames)) * 0.001

    class Idle:
        pose = True

        def __init__(self):
            self.calls = []

        def run(self, inputs):
            self.calls.append(np.concatenate([inputs[k].ravel() for k in ("history", "goal", "pose")]))
            return np.zeros((1, 29))

    def capture(length):
        policy = Idle()
        sim.rollouts(sim.build_model(XML), policy, [(5, frames[:length], frames[0, 18:47])], "nominal")
        return np.stack(policy.calls)

    short, long = capture(probe.FRAMES), capture(len(frames))
    assert len(short) >= 101
    np.testing.assert_array_equal(short[:100], long[:100])
    assert not np.array_equal(short[100], long[100])
