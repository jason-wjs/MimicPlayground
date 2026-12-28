"""Only compare the exact nine official policy exports on a common set of paired starts."""

import json
from pathlib import Path

import pytest

from mimicplayground import dashboard
from mimicplayground.compare import read

DEV = Path(__file__).resolve().parents[1] / "benchmarks/g1_dev_v1/full323k.json"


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
