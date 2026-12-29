"""Single-thread cost measurements use the reference rollout and keep every result private."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from mimicplayground import cli, replay_benchmark, replay_profile, sim

XML = Path("external/MimicNow/data/g1_description/g1_29dof.xml")


class Constant:
    pose = False
    residual = False

    def predict(self, inputs):
        a = np.zeros((len(inputs["history"]), 29), np.float32)
        assert ("reference" in inputs) == self.residual
        return (a, a) if self.residual else (a,)

    def run(self, inputs):
        return self.predict(inputs)[0]


@pytest.mark.skipif(not XML.exists(), reason="Requires G1 XML")
@pytest.mark.parametrize(
    ("pose", "residual", "profile"),
    [(False, False, "nominal"), (True, False, "dr"), (False, True, "delay20")],
)
def test_components_partition_thread_cpu_without_counting_mj_step_twice(pose, residual, profile):
    model = sim.build_model(XML)
    clips = replay_benchmark.synthetic(4)
    policy = Constant()
    policy.pose = pose
    policy.residual = residual
    saved = (sim.mj.mj_step, sim.Episode.step, sim.goal, sim.reference, policy.predict)
    result = replay_profile.measure(model, policy, clips, profile, 2, 2)
    assert (sim.mj.mj_step, sim.Episode.step, sim.goal, sim.reference, policy.predict) == saved
    order = [s["instrumented"] for s in result["passes"]]
    assert order == [False, True, True, False]
    steps = result["steps"]
    assert result["batch"] == 2 and result["clips"] == 4 and steps > 0
    assert 0 <= result["failed"] <= 4
    for trial in result["passes"]:
        assert trial["cpu_s"] > 0 and trial["wall_s"] > 0
        if trial["instrumented"]:
            c = trial["calls"]
            seconds = trial["components_s"]
            assert set(seconds) == {
                "setup",
                "observe",
                "reference",
                "predict",
                "integrate",
                "control",
                "metrics",
                "other",
            }
            assert sum(seconds.values()) == pytest.approx(trial["cpu_s"])
            assert min(seconds.values()) > 0
            assert c["integrate"] == steps * 4
            assert c["observe"] == c["control"] == steps
            assert c["setup"] == c["metrics"] == 4
            assert c["predict"] == c["reference"] > 0
        else:
            assert "components_s" not in trial
    assert "clip_id" not in json.dumps(result)


@pytest.mark.skipif(not XML.exists(), reason="Requires G1 XML")
def test_errors_restore_hooks_and_never_emit_a_timing(tmp_path, monkeypatch):
    class Broken(Constant):
        def predict(self, inputs):
            if sim.Episode.step is not original[0]:
                raise RuntimeError("policy error")
            return super().predict(inputs)

    original = (sim.Episode.step, sim.mj.mj_step, sim.Episode.observe)
    with pytest.raises(RuntimeError, match="policy error"):
        replay_profile.measure(sim.build_model(XML), Broken(), replay_benchmark.synthetic(4), "nominal", 4, 1)
    assert (sim.Episode.step, sim.mj.mj_step, sim.Episode.observe) == original


def test_benchmark_requires_all_clips_to_match_and_refuses_counter_drift(monkeypatch):
    def same(*args):
        return {i: {"steps": 10, "failed": False} for i in range(4)}

    monkeypatch.setattr(sim, "rollouts", same)
    clips = replay_benchmark.synthetic(4)
    with pytest.raises(ValueError, match="calls"):
        replay_profile.measure(None, Constant(), clips, "dr", 4, 1)
    state = []

    def unstable(*args):
        state.append(1)
        return {i: {"steps": 10, "failed": len(state) > 1} for i in range(4)}

    monkeypatch.setattr(sim, "rollouts", unstable)
    with pytest.raises(ValueError, match="differ"):
        replay_profile.measure(None, Constant(), clips, "dr", 4, 1)


@pytest.mark.parametrize(("batch", "trials"), [(0, 2), (5, 1), (True, 1), (1, 0), (1, -1)])
def test_invalid_sizes(batch, trials):
    with pytest.raises(ValueError):
        replay_profile.measure(None, None, replay_benchmark.synthetic(4), "dr", batch, trials)


def test_cpu_breakdown_uses_an_explicit_separate_mode(tmp_path, monkeypatch):
    cmd = [
        "mplay",
        "replay-bench",
        "test.onnx",
        "--synthetic",
        "4",
        "--cpu",
        str(min(os.sched_getaffinity(0))),
        "--breakdown",
        "4",
        "--out",
        str(tmp_path / "profile.json"),
    ]
    monkeypatch.setattr(sys, "argv", cmd)
    monkeypatch.setattr(replay_benchmark, "benchmark", lambda args: {"batch": args.breakdown})
    cli.main()
    assert json.loads((tmp_path / "profile.json").read_text()) == {"batch": 4}
    monkeypatch.setattr(sys, "argv", cmd + ["--step-probe", "4"])
    with pytest.raises(SystemExit):
        cli.main()
