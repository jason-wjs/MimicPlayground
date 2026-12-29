"""Cross-core trial numbers belong only to the policies actually measured."""

import json
from pathlib import Path

import pytest

from mimicplayground.compare import read
from mimicplayground.dashboard import dev_groups, release_inputs
from mimicplayground.evaluate import save

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"
STUDY = ROOT / "cpu_replay_v1/latency-bones-budget30.json"
DEV = ROOT / "g1_dev_v1/bones129k.json"


def test_latency_repeats_match_only_the_requested_policies(tmp_path):
    assert release_inputs(ROOT)["latency_studies"] == [
        STUDY,
        STUDY.with_name("latency-bones-official.json"),
        STUDY.with_name("latency-full-official.json"),
    ]
    item = read(STUDY)
    one = item["runs"][0]
    item["runs"] = [one]
    one["trials"][0]["extra"] = "not-public"
    copy = tmp_path / "study.json"
    save(copy, item)
    [data] = dev_groups([DEV], [copy])
    [obs] = [r for r in data["runs"] if "latency_trials" in r]
    assert (obs["method"], obs["recipe"], obs["seed"]) == ("mimicnow", "budget30", 1)
    first, second = obs["latency_trials"]
    assert first["p99_ms"] == pytest.approx(2.3831, abs=0.0001)
    assert first["samples"] == second["samples"] == 9413
    assert second["max_ms"] > first["max_ms"]
    assert "not-public" not in json.dumps(data)
    assert "policy_sha256" not in json.dumps(data)
    assert not any("latency_trials" in r for r in dev_groups([DEV])[0]["runs"])


@pytest.mark.parametrize(
    "invalid",
    [
        "scope",
        "policy",
        "count",
        "reuse",
        "guard",
        "absent",
        "partial",
        "threshold",
        "order",
        "nan",
        "status",
        "profiles",
        "checkpoint",
        "version",
        "fixture",
    ],
)
def test_reject_unverified_or_mismatched_pairs(tmp_path, invalid):
    study = read(STUDY)
    first = study["runs"][0]
    a, b = first["trials"]
    if invalid == "scope":
        study["diagnostic_only"] = False
    if invalid == "policy":
        first["policy_sha256"] = "0" * 64
    if invalid == "count":
        b["samples"] += 1
    if invalid == "reuse":
        study["runs"].append(first)
    if invalid == "guard":
        a["off_cpu_pct"] = 11
    if invalid == "absent":
        first["seed"] = 10
    if invalid == "partial":
        first["trials"].pop()
    if invalid == "threshold":
        study["limit_ms"] = 100
    if invalid == "order":
        a["p99_ms"] = 0.0
    if invalid == "nan":
        a["max_ms"] = float("nan")
    if invalid == "status":
        first["both_below_limit"] = False
    if invalid == "profiles":
        a["at_or_above_limit"] = 1
    if invalid == "checkpoint":
        first["checkpoint_sha256"] = "1" * 64
    if invalid == "version":
        study["ort"] = "0.0.1"
    if invalid == "fixture":
        study["fixture_sha256"] = "1" * 64
    path = tmp_path / "study.json"
    path.write_text(json.dumps(study))
    with pytest.raises(ValueError):
        dev_groups([DEV], [path])
