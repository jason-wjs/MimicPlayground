"""Require matching policies, clocks and reward terms for the optional training trace."""

import json
from pathlib import Path

import pytest

from mimicplayground import curve_view, dashboard
from mimicplayground.compare import read
from mimicplayground.evaluate import save

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"
CURVES = ROOT / "g1_curves_v1"
TRACE = CURVES / "traces/nabla-native6h-s0.json"


def published():
    return next(path for path in CURVES.glob("*-updates.json") if read(path)["method"] == "nablamimic")


def test_select_exact_native_actor_sequence_before_adding_training_samples(tmp_path):
    inputs = dashboard.release_inputs(ROOT)
    assert TRACE in inputs["nabla_traces"]
    raw = read(TRACE)
    raw["trace"][9]["private"] = "must stay out"
    path = tmp_path / "trial.json"
    save(path, raw)
    rows = curve_view.series(inputs["curves"], traces=[path])
    linked = [(series, run) for series in rows for run in series["runs"] if "training" in run]
    assert len(linked) == 1
    report, run = linked[0]
    assert run["seed"] == 0 and report["axis"] == "updates"
    episode = run["training"]
    assert episode["samples"][65][0] == 43650
    assert episode["samples"][65][1] == raw["trace"][65]["rew_mean"]
    assert episode["samples"][67][2] == raw["trace"][67]["critic_loss"]
    assert len(episode["samples"]) == 151
    assert episode["exchange"] == 44000
    assert sum(1 for x in raw["trace"] if x["iter"] == episode["exchange"]) == 1
    assert "must stay out" not in json.dumps(rows)
    assert "sha256" not in json.dumps(episode)
    assert "training" not in curve_view.series([published()])[0]["runs"][0]


@pytest.mark.parametrize(
    "field,value",
    [
        (("seed",), 30),
        (("timing_eligible",), True),
        (("action_rate_space",), "torque"),
        (("exchange", "updates"), 43750),
        (("exchange", "elapsed_s_approx"), 0),
        (("trace", 8, "iter"), 40000),
        (("trace", 35, "replay_rows"), 2),
        (("trace", 8, "rew_mean"), 123.0),
        (("trace", 3, "wall_s"), 0),
        (("trace", 11, "critic_loss"), -5),
        (("trace", 5, "term_rate"), 1.5),
        (("extrema_iterations", "term_rate"), 43700),
        (("snapshots", 2, "policy_sha256"), "a" * 64),
        (("snapshots", 2, "trainer_s"), 2),
        (("snapshots", 4, "observer_s"), 125.0),
        (("snapshots", 0, "before", "iter"), 42980),
        (("snapshots", 3, "after", "actor_loss"), 9.0),
    ],
)
def test_wrong_or_altered_trace_is_rejected(tmp_path, field, value):
    data = read(TRACE)
    branch = data
    for key in field[:-1]:
        branch = branch[key]
    branch[field[-1]] = value
    file = tmp_path / "changed.json"
    save(file, data)
    with pytest.raises(ValueError):
        curve_view.series([published()], traces=[file])


def test_never_drop_a_trace_or_attach_it_to_the_wrong_clock(tmp_path):
    with pytest.raises(ValueError):
        curve_view.series([], traces=[TRACE])
    with pytest.raises(ValueError):
        curve_view.series([published()], traces=[TRACE, TRACE])
    with pytest.raises(ValueError):
        curve_view.series([CURVES / "nabla-native6h-s0-time.json"], traces=[TRACE])
    report = read(published())
    report["implementation"]["commit"] = "1" * 40
    path = tmp_path / "wrong.json"
    save(path, report)
    with pytest.raises(ValueError):
        curve_view.series([path], traces=[TRACE])
