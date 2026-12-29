"""Only compare the exact nine official policy exports on a common set of paired starts."""

import json
from pathlib import Path

import pytest

from mimicplayground import dashboard
from mimicplayground.compare import read

DEV = Path(__file__).resolve().parents[1] / "benchmarks/g1_dev_v1/full323k.json"
STUDIES = DEV.parents[1] / "g1_starts_v1"
POLICY = "xm-official-s1.json"
CHECK = STUDIES / "population" / POLICY
TIMING = DEV.parents[1] / "g1_failure_timing_v1" / POLICY


def test_population_requires_paired_and_full_evidence_in_either_order():
    paths = [CHECK, STUDIES / "official.json"]
    d = dashboard.dev_groups([DEV], start_studies=paths, failure_timing=[TIMING])
    assert d == dashboard.dev_groups([DEV], start_studies=paths[::-1], failure_timing=[TIMING])
    (row,) = d[0]["starts"]["official"]["population"]
    assert (row["method"], row["seed"]) == ("xmimic", 1)
    assert row["windows"]["100"] == {
        "eligible": 190050,
        "failed": 15,
        "low": 4044,
        "low_failed": 12,
        "reference": 111273,
        "reference_failed": 0,
        "paired_low_failed": 1,
        "disagreements": 0,
    }
    assert row["windows"]["25"]["failed"] == 13
    assert "sha256" not in json.dumps(row)
    for studies, timing in ((paths, []), ([CHECK], [TIMING]), (paths + [CHECK], [TIMING])):
        with pytest.raises(ValueError):
            dashboard.dev_groups([DEV], start_studies=studies, failure_timing=timing)


@pytest.mark.parametrize(
    "change",
    [
        "ids",
        "policy",
        "runtime",
        "window",
        "source",
        "drop",
        "contradiction",
        "matrix",
        "total",
        "extra",
        "monotone",
        "nominal",
        "metadata",
        "shape",
        "negative",
        "wrong_type",
        "sum",
    ],
)
def test_population_is_bound_to_the_same_pairs_and_full_replay(tmp_path, change):
    p = read(CHECK)
    g = p["groups"]
    if change == "ids":
        p["selection_sha256"] = "a" * 64
    elif change == "policy":
        p["policy_sha256"] = "a" * 64
    elif change == "runtime":
        p["runtime"]["numpy"] = "other"
    elif change == "window":
        g["faster_other"]["50"]["failed"] = 1
        g["faster_other"]["50"]["failed_recordings"] = 1
    elif change == "source":
        g["slow_low"]["100"]["failed_recordings"] = 13
    elif change == "drop":
        del g["discovery"]
    elif change == "contradiction":
        p["prefix_vs_full"]["100"]["reference"] = [[732, 1], [0, 0]]
    elif change == "matrix":
        p["prefix_vs_full"]["100"]["low"] = [[730, 0], [0, 3]]
    elif change == "total":
        g["slow_reference"]["full"]["failed"] += 1
    elif change == "extra":
        g["slow_low"]["25"]["private"] = "motion"
    elif change == "monotone":
        g["slow_low"]["25"]["failed"] += 1
    elif change == "nominal":
        p["profile"] = "dr"
    elif change == "metadata":
        p["pairs"] = 734
    elif change == "shape":
        p["prefix_vs_full"]["100"]["low"] = [[732], [0, 1]]
    elif change == "negative":
        p["prefix_vs_full"]["100"]["low"] = [[733, -1], [1, 0]]
    elif change == "wrong_type":
        g["faster_low"]["100"]["failed"] = True
    elif change == "sum":
        p["prefix_vs_full"]["25"]["low"][0][0] -= 1
    path = tmp_path / "study.json"
    path.write_text(json.dumps(p))
    with pytest.raises(ValueError):
        dashboard.dev_groups([DEV], start_studies=[path, STUDIES / "official.json"], failure_timing=[TIMING])


def test_show_disagreement_instead_of_assuming_full_replay_is_identical(tmp_path):
    p = read(CHECK)
    for matrix in p["prefix_vs_full"].values():
        matrix["low"] = [[731, 1], [1, 0]]
    path = tmp_path / "study.json"
    path.write_text(json.dumps(p))
    (d,) = dashboard.dev_groups(
        [DEV], start_studies=[STUDIES / "official.json", path], failure_timing=[TIMING]
    )
    row = d["starts"]["official"]["population"][0]["windows"]["100"]
    assert row["disagreements"] == 2
    assert row["paired_low_failed"] == 1


def sample():
    d = read(DEV)
    report = {
        "schema": "full-start-height-v1",
        "protocol": d["protocol"],
        "recipe": "official",
        "diagnostic_only": True,
        "selection_sha256": "c" * 64,
        "pairs": 21,
        "profile": "nominal",
        "primary_step": 100,
        "control_hz": 50,
        "runtime": {k: d[k] for k in ("mujoco", "ort", "xml_sha256")},
        "methods": {},
    }
    for row in d["runs"]:
        if row["recipe"] != "official" or not 1 <= row["seed"] <= 3:
            continue
        trial = {k: row[k] for k in ("seed", "policy_sha256", "checkpoint_sha256", "checkpoint_s")}
        trial["steps"] = {
            str(k): {"low_only": i, "reference_only": 1, "both": 1, "neither": 19 - i}
            for i, k in enumerate([25, 50, 100])
        }
        series = report["methods"].setdefault(
            row["method"],
            {
                "trials": [],
                "consistent": {
                    str(k): {"low": 1, "reference": 2, "low_only": 0, "reference_only": 1}
                    for k in (25, 50, 100)
                },
            },
        )
        series["trials"].append(trial)
    return report


def load(tmp_path, d):
    study = tmp_path / "probe.json"
    study.write_text(json.dumps(d))
    return dashboard.dev_groups([DEV], start_studies=[study])[0]


def test_pair_results_follow_the_selected_recipe_and_exact_policy(tmp_path):
    d = sample()
    d["commands"] = ["private-path"]
    d["methods"]["xmimic"]["trials"][1]["motion"] = "private-path"
    result = load(tmp_path, d)
    p = result["starts"]["official"]
    assert p["pairs"] == 21
    assert "private-path" not in json.dumps(result)
    assert "policy_sha256" not in json.dumps(p)
    assert len(p["methods"]) == 3
    assert p["methods"]["xmimic"]["trials"][0]["steps"]["100"]["low_only"] == 2
    with pytest.raises(ValueError):
        dashboard.dev_groups([], start_studies=[tmp_path / "probe.json"])
    with pytest.raises(ValueError):
        dashboard.dev_groups([DEV], start_studies=[tmp_path / "probe.json"] * 2)


@pytest.mark.parametrize(
    "error",
    [
        "policy",
        "export",
        "seed",
        "missing",
        "negative",
        "total",
        "boolean",
        "monotone",
        "intersection",
        "extra",
        "primary",
        "runtime",
        "selection",
        "eligible",
        "hz",
        "time",
    ],
)
def test_no_partial_or_inconsistent_paired_start_cohorts(tmp_path, error):
    d = sample()
    item = d["methods"]["xmimic"]
    row = item["trials"][0]
    primary = row["steps"]["100"]
    if error == "policy":
        row["checkpoint_sha256"] = "0" * 64
    if error == "export":
        row["policy_sha256"] = "1" * 64
    if error == "seed":
        row["seed"] = 2
    if error == "missing":
        item["trials"].pop()
    if error == "negative":
        primary.update(low_only=-1, neither=20)
    if error == "total":
        primary["neither"] -= 1
    if error == "boolean":
        primary["both"] = True
    if error == "monotone":
        primary.update(low_only=0, neither=19)
    if error == "intersection":
        item["consistent"]["25"]["low"] = 3
    if error == "extra":
        d["methods"]["unknown"] = item
    if error == "primary":
        d["primary_step"] = 25
    if error == "runtime":
        d["runtime"]["ort"] = "other"
    if error == "selection":
        d["selection_sha256"] = "unbound"
    if error == "eligible":
        d["diagnostic_only"] = False
    if error == "hz":
        d["control_hz"] = 20
    if error == "time":
        row["checkpoint_s"] += 1
    with pytest.raises(ValueError):
        load(tmp_path, d)
