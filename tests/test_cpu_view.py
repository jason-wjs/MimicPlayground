"""CPU component timings must match the actual policies and development trajectories."""

import json
from pathlib import Path

import pytest

from mimicplayground import cpu_view
from mimicplayground.compare import read
from mimicplayground.data import sha

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"
DEV = ROOT / "g1_dev_v1/bones129k.json"
TRIAL = ROOT / "cpu_replay_v1/components/xmimic-official-s1-nominal.json"


def test_cost_shares_use_total_instrumented_cpu_and_speed_uses_plain_time(tmp_path):
    original = read(TRIAL)
    original["private"] = "motion.onnx"
    f = tmp_path / "trial.json"
    f.write_text(json.dumps(original))
    (r,) = cpu_view.series([f], [DEV])
    assert "motion.onnx" not in json.dumps(r)
    assert (r["method"], r["recipe"], r["seed"]) == ("xmimic", "official", 1)
    assert r["steps"] == 186072 and r["batch"] == 96 and r["repeats"] == 2
    a, b, c, d = original["passes"]
    timed = b["cpu_s"] + c["cpu_s"]
    assert r["steps_per_s"] == pytest.approx(2 * r["steps"] / (a["wall_s"] + d["wall_s"]))
    assert r["cpu_ratio"] == pytest.approx(timed / (a["cpu_s"] + d["cpu_s"]))
    assert sum(r["shares"].values()) == pytest.approx(1)
    assert r["shares"]["predict"] == pytest.approx(
        (b["components_s"]["predict"] + c["components_s"]["predict"]) / timed
    )
    assert r["shares"]["integrate"] == pytest.approx(0.43744, abs=1e-5)


@pytest.mark.parametrize(
    "change",
    [
        lambda v: v.update(protocol="x"),
        lambda v: v.update(selection="synthetic-v1"),
        lambda v: v.update(policy_sha256="b" * 64),
        lambda v: v.update(ids_sha256="b" * 64),
        lambda v: v.update(xml_sha256="b" * 64),
        lambda v: v.update(ort="1.0"),
        lambda v: v.update(mujoco="1.0"),
        lambda v: v.update(profile="unknown"),
        lambda v: v.update(steps=174749),
        lambda v: v.update(failed=True),
        lambda v: v.update(batch=0),
        lambda v: v.update(batch=513),
        lambda v: v["passes"].pop(),
        lambda v: v["passes"][0].update(cpu_s=0),
        lambda v: v["passes"][0].update(components_s={}),
        lambda v: v["passes"][1].update(instrumented=False),
        lambda v: v["passes"][1]["calls"].update(integrate=10),
        lambda v: v["passes"][1]["calls"].update(predict=133),
        lambda v: v["passes"][1]["components_s"].update(predict=0.1),
        lambda v: v["passes"][1]["components_s"].update(integrate=float("nan")),
        lambda v: v["passes"][1]["components_s"].update(private=0),
        lambda v: v["passes"][3].update(wall_s=-1),
    ],
)
def test_inconsistent_or_mislabelled_passes_are_rejected(tmp_path, change):
    obj = read(TRIAL)
    change(obj)
    f = tmp_path / "trial.json"
    f.write_text(json.dumps(obj))
    with pytest.raises(ValueError):
        cpu_view.series([f], [DEV])


def test_repeated_profiles_and_unmatched_policies_do_not_enter_dashboard():
    with pytest.raises(ValueError):
        cpu_view.series([TRIAL, TRIAL], [DEV])
    with pytest.raises(ValueError):
        cpu_view.series([TRIAL], [])
    assert cpu_view.series([], []) == []


def test_release_and_step_probe_repeat_the_same_reference_and_outcomes():
    source = ROOT.parent / "src/mimicplayground"
    for path in TRIAL.parent.glob("*.json"):
        d = read(path)
        earlier = read(path.parents[1] / "step" / path.name)
        assert d["timing_sha256"] == sha(source / "replay_profile.py")
        assert d["reference_sha256"] == sha(source / "sim.py")
        for k in (
            "policy_sha256",
            "reference_sha256",
            "xml_sha256",
            "ids_sha256",
            "ort",
            "mujoco",
            "numpy",
            "profile",
        ):
            assert d[k] == earlier[k]
        assert all(t[k] == d[k] for t in earlier["trials"] for k in ("steps", "failed", "batch"))
