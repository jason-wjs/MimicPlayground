import json
from copy import deepcopy
from pathlib import Path

import pytest

from mimicplayground import paired_view
from mimicplayground.compare import read
from mimicplayground.evaluate import save
from mimicplayground.paired_train import simulation_capacity
from mimicplayground.robots import robot

HERE = Path(__file__).resolve().parents[1] / "benchmarks/paired304k_v1"
AUDIT = HERE / "data.json"
PD = HERE / "standing_pd.json"


def test_actual_cross_robot_controls_keep_denominators_and_null_errors():
    data = paired_view.series([AUDIT, PD])
    assert data["train"] == 303789 and data["heldout"] == 296 and data["recordings"] == 110
    assert [(r["robot"], r["train_steps"]) for r in data["robots"]] == [
        ("g1", 203276616),
        ("h2", 239344459),
        ("a3", 232864336),
    ]
    [trial] = data["trials"]
    assert trial["recipe"] == "standing-pd" and trial["common"] == 0
    g1, h2, a3 = trial["rows"]
    assert g1["native"] == g1["g1_duration"]
    assert h2["native"]["step_fraction"] == pytest.approx(20033 / 317586)
    assert h2["g1_duration"]["step_fraction"] == pytest.approx(20033 / 269776)
    assert a3["native"]["common"] is None and a3["native"]["completed"] == 0


def learned(seeds=(1, 2, 3)):
    d = read(PD)
    d.pop("success_patterns", None)
    rows = d.pop("runs")
    d.update(recipe="stage1", common_completed=3, runs=[])
    for seed in seeds:
        for row in deepcopy(rows):
            row.update(
                seed=seed,
                checkpoint_s=1400.5 + seed,
                updates=12000,
                simulation_capacity=simulation_capacity(robot(row["robot"])),
                onnx_max_abs_err=1e-6,
                policy_sha256="1" * 64,
                checkpoint_sha256="2" * 64,
            )
            for p in row["profiles"].values():
                p.update(
                    completed=5,
                    fell=291,
                    common_mean=p["prefix_mean"].copy(),
                    complete_mean=p["prefix_mean"].copy(),
                )
            if row["robot"] != "g1":
                row["duration_change"].update(both_completed=4, lost=1, recovered=1, both_failed=290)
            d["runs"].append(row)
    return d


def pattern_report(seeds=(1,)):
    data = learned(seeds)
    # Each robot completes five motions. They are not the same five motions.
    row = {"11111": 3, "01111": 1, "11000": 1, "10100": 1, "00011": 1, "00000": 289}
    data["success_patterns"] = [{"seed": seed, "counts": row.copy()} for seed in seeds]
    return data


def test_separate_physical_falls_and_numerical_stops(tmp_path):
    d = pattern_report()
    p = d["runs"][2]["profiles"]["native"]
    p.update(fell=290, numerical_stops=1, warning_counts={"BADQACC": 1})
    save(tmp_path / "example.json", d)
    [trial] = paired_view.series([AUDIT, tmp_path / "example.json"])["trials"]
    a3 = trial["rows"][2]["native"]
    assert (a3["completed"], a3["fell"], a3["numerical_stops"]) == (5, 290, 1)
    for bad in ({"warning_counts": {"unknown": 1}}, {"numerical_stops": 0}, {"fell": 291}):
        invalid = deepcopy(d)
        invalid["runs"][2]["profiles"]["native"].update(bad)
        save(tmp_path / "bad.json", invalid)
        with pytest.raises(ValueError):
            paired_view.series([AUDIT, tmp_path / "bad.json"])


def test_pairing_tracks_shared_losses_across_robots_and_both_durations(tmp_path):
    d = pattern_report()
    d["runs"].reverse()
    d["success_patterns"][0]["extra"] = "HIDDEN"
    save(tmp_path / "learned.json", d)
    [trial] = paired_view.series([AUDIT, tmp_path / "learned.json"])["trials"]
    assert "HIDDEN" not in json.dumps(trial)
    assert trial["outcomes"]["native"] == {"111": 3, "011": 1, "110": 1, "101": 1, "000": 290}
    assert trial["outcomes"]["g1_duration"] == {"111": 3, "011": 2, "100": 2, "000": 289}
    assert trial["outcomes"]["both"] == 3
    assert trial["outcomes"]["joint"] == d["success_patterns"][0]["counts"]


def test_released_stage1_agrees_with_both_grids_and_preserves_seed_one():
    [first, *rest] = paired_view.series([AUDIT, AUDIT.with_name("stage1.json")])["trials"]
    assert first["recipe"] == "stage1" and first["seed"] == 1
    assert first["outcomes"]["joint"] == {
        "00000": 7,
        "00101": 1,
        "01111": 2,
        "11010": 1,
        "11101": 1,
        "11111": 284,
    }
    assert first["outcomes"]["both"] == 284
    assert first["common"] <= 284
    assert [row["native"]["completed"] for row in first["rows"]] == [286, 288, 288]
    assert [row["g1_duration"]["completed"] for row in first["rows"]] == [286, 287, 288]
    assert [row["native"]["numerical_stops"] for row in first["rows"]] == [0, 0, 1]
    assert all(t["common"] == first["common"] for t in rest)


@pytest.mark.parametrize("error", ["trials", "seed", "counts", "value", "duration", "global", "alias"])
def test_reject_patterns_incompatible_with_any_measured_totals(tmp_path, error):
    d = pattern_report()
    p = d["success_patterns"][0]
    counts = p["counts"]
    if error == "trials":
        d["success_patterns"].append(p)
    elif error == "seed":
        p["seed"] = True
    elif error == "counts":
        counts["00000"] -= 1
    elif error == "value":
        counts["11000"] = True
    elif error == "duration":
        counts.pop("01111")
        counts.pop("00000")
        counts.update({"01100": 1, "00011": 2, "00000": 288})
    elif error == "global":
        d["common_completed"] = 2
    elif error == "alias":
        counts["trace"] = counts.pop("11000")
    save(tmp_path / "bad.json", d)
    with pytest.raises(ValueError):
        paired_view.series([AUDIT, tmp_path / "bad.json"])


def test_learned_rows_have_one_fixed_intersection_per_cohort(tmp_path):
    d = learned()
    d["runs"].reverse()
    d["runs"][0]["private_name"] = "HIDDEN"
    d["runs"][1]["profiles"]["native"]["common_mean"]["internal_path"] = "HIDDEN"
    save(tmp_path / "example.json", d)
    data = paired_view.series([AUDIT, PD, tmp_path / "example.json"])
    assert "HIDDEN" not in json.dumps(data)
    assert [t["seed"] for t in data["trials"]] == [1, 2, 3, None]
    t = data["trials"][0]
    assert t["common"] == 3 and t["policies"] == 9
    assert [r["robot"] for r in t["rows"]] == ["g1", "h2", "a3"]
    r = t["rows"][1]
    assert r["native"]["common"]["pelvis_pos_err_m"] > 0
    assert r["lost"] == r["recovered"] == 1 and r["checkpoint_s"] == 1401.5


def two_seed_report():
    d = pattern_report(seeds=(1, 2))
    counts = {k * 2: n for k, n in d["success_patterns"][0]["counts"].items()}
    # 11000 and 10100 trade intervals. Only H2 and A3 at native duration vary.
    del counts["1100011000"], counts["1010010100"]
    counts.update({"1100010100": 1, "1010011000": 1})
    d["across_seeds"] = {"seeds": [1, 2], "counts": counts}
    return d


def test_repeated_outcomes_use_the_same_interval_in_every_seed(tmp_path):
    d = two_seed_report()
    d["runs"].reverse()
    d["success_patterns"].reverse()
    save(tmp_path / "pair.json", d)
    a, b = paired_view.series([AUDIT, tmp_path / "pair.json"])["trials"]
    assert a["repeats"] == b["repeats"]
    native = a["repeats"]["native"]
    assert native["g1"] == [5, 0, 291]
    assert native["h2"] == native["a3"] == [4, 2, 290]
    assert native["all"] == 3 and native["none"] == 290
    other = a["repeats"]["g1_duration"]
    assert other["h2"] == other["a3"] == [5, 0, 291]
    assert other["all"] == 3 and other["none"] == 289
    assert a["repeats"]["seeds"] == [1, 2]


@pytest.mark.parametrize("issue", ["order", "boolean", "counts", "joint", "common", "missing", "raw"])
def test_cross_seed_histogram_requires_matching_trials_and_joint_counts(tmp_path, issue):
    d = two_seed_report()
    proof = d["across_seeds"]
    counts = proof["counts"]
    if issue == "order":
        proof["seeds"].reverse()
    elif issue == "boolean":
        proof["seeds"][0] = True
    elif issue == "counts":
        counts["1100010100"] = True
    elif issue == "joint":
        counts["1100011000"] = counts.pop("1100010100")
    elif issue == "common":
        d["common_completed"] = 2
    elif issue == "missing":
        del d["success_patterns"]
    else:
        proof["names"] = ["private"]
    save(tmp_path / "pair.json", d)
    with pytest.raises(ValueError):
        paired_view.series([AUDIT, tmp_path / "pair.json"])


@pytest.mark.parametrize(
    "issue",
    [
        "rows",
        "repeat",
        "sources",
        "debug",
        "calibration",
        "clock",
        "profiles",
        "targets",
        "lost",
        "common",
        "missing",
        "values",
        "late",
        "peak",
        "onnx",
        "capacity",
    ],
)
def test_reject_mismatched_robot_or_profile_evidence(tmp_path, issue):
    d = learned()
    x = d["runs"][1]
    p = x["profiles"]["native"]
    if issue == "rows":
        d["runs"].pop()
    if issue == "repeat":
        d["runs"][-1] = x
    if issue == "sources":
        d["source_sha256"] = "a" * 64
    if issue == "debug":
        d["recipe"] = "stage1-debug"
    if issue == "calibration":
        d = learned((0, 1))
    if issue == "clock":
        x["checkpoint_s"] = 0
    if issue == "profiles":
        del x["profiles"]["g1_duration"]
    if issue == "targets":
        p["total_steps"] += 1
    if issue == "lost":
        x["duration_change"]["lost"] += 1
    if issue == "common":
        d["common_completed"] = 5
    if issue == "missing":
        p["common_mean"] = None
    if issue == "values":
        p["common_mean"]["ankle_pos_err_m"] = -1
    if issue == "late":
        x["updates"] = 80
    if issue == "peak":
        p["step_fraction"] += 0.1
    if issue == "onnx":
        x["onnx_max_abs_err"] = 1.1
    if issue == "capacity":
        x["simulation_capacity"]["njmax"] = 600
    save(tmp_path / "bad.json", d)
    with pytest.raises(ValueError):
        paired_view.series([AUDIT, tmp_path / "bad.json"])


@pytest.mark.parametrize("issue", ["names", "count", "duration", "robot", "rates", "selection", "split"])
def test_reject_unmatched_audit(tmp_path, issue):
    d = read(AUDIT)
    if issue == "names":
        d["robots"]["a3"]["robot"] = "unexpected"
    if issue == "count":
        d["train"]["clips"] += 1
    if issue == "duration":
        d["robots"]["h2"]["train"]["hours"] += 0.1
    if issue == "robot":
        del d["robots"]["h2"]
    if issue == "rates":
        d["control_hz"] = 30
    if issue == "selection":
        d["selection_sha256"] = "3" * 64
    if issue == "split":
        d["robots"]["a3"]["heldout"]["frames_50hz"] -= 1
    save(tmp_path / "bad.json", d)
    with pytest.raises(ValueError):
        paired_view.series([tmp_path / "bad.json", PD])
