"""Adding trackers can change the population, but cannot rewrite retained policies."""

import json
import shutil
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from mimicplayground import cli, release_extension, report
from mimicplayground.compare import read
from mimicplayground.evaluate import save

OFFICIAL = Path(__file__).resolve().parents[1] / "benchmarks/official_g1_v1/comparison.json"


@pytest.fixture
def original(tmp_path):
    """A smaller official report without paired conditions or NablaMimic."""
    dst = tmp_path / "comparison"
    dst.mkdir()
    src = OFFICIAL.with_suffix("")
    data = read(OFFICIAL)
    manifest = read(src / "dataset_manifest.json")
    manifest.pop("first_passes", None)
    for name in ("fixed_budget", "speedrun", "pareto"):
        data[name] = [r for r in data[name] if r["method"] != "nablamimic"]
    manifest["runs"] = {r["run"]: manifest["runs"][r["run"]] for r in data["fixed_budget"]}
    pairs = read(src / "paired.json")
    pairs.pop("nablamimic")
    save(dst.with_suffix(".json"), data)
    save(dst / "dataset_manifest.json", manifest)
    save(dst / "paired.json", pairs)
    save(dst / "pareto.json", data["pareto"])
    report.write_csv(dst / "fixed_budget.csv", data["fixed_budget"])
    report.write_csv(dst / "speedrun.csv", [report.speed_row(r) for r in data["speedrun"]])
    return dst.with_suffix(".json")


def test_verify_a_smaller_original_against_actual_report(original, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["mplay", "check-extension", str(original), str(OFFICIAL)])
    cli.main()
    result = json.loads(capsys.readouterr().out)
    assert result["retained_runs"] == 9
    assert result["added_runs"] == sorted(
        row["run"] for row in read(OFFICIAL)["fixed_budget"] if row["method"] == "nablamimic"
    )
    assert result["frontier_displaced"] == result["frontier_added"] == []
    assert result["common_before"] is None and result["common_after"] > 0
    with pytest.raises(ValueError, match="removed"):
        release_extension.check(OFFICIAL, original)


def test_no_changes_and_no_raw_replay_dependency():
    result = release_extension.check(OFFICIAL, OFFICIAL)
    assert result["common_before"] == result["common_after"]
    assert result["max_common_mpjpe_shift_mm"] == 0
    assert result["coverage_updates"] == result["added_runs"] == []


@pytest.mark.parametrize("which", ["checkpoint_sha256", "policy_sha256", "upstream", "replay_s"])
def test_replacing_retained_run_provenance_is_not_an_extension(original, which):
    path = original.with_suffix("") / "dataset_manifest.json"
    manifest = read(path)
    run = manifest["runs"]["partymimic-official-s1"]
    run[which] = run[which] + 1 if which == "replay_s" else "b" * 64
    save(path, manifest)
    with pytest.raises(ValueError):
        release_extension.check(original, OFFICIAL)


def test_extension_checks_each_download_before_comparing(tmp_path):
    dst = tmp_path / "comparison"
    shutil.copytree(OFFICIAL.with_suffix(""), dst)
    shutil.copyfile(OFFICIAL, dst.with_suffix(".json"))
    path = dst / "speedrun.csv"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="speedrun.csv"):
        release_extension.check(OFFICIAL, dst.with_suffix(".json"))


def test_retained_filename_is_checked_even_if_its_csv_was_regenerated(original, tmp_path):
    doc = read(original)
    row = next(r for r in doc["fixed_budget"] if r["method"] == "partymimic")
    row["file"] = "other.pt"
    save(original, doc)
    updated = tmp_path / "new.csv"
    report.write_csv(updated, doc["fixed_budget"])
    updated.replace(original.with_suffix("") / "fixed_budget.csv")
    with pytest.raises(ValueError, match="fixed-budget"):
        release_extension.check(original, OFFICIAL)


def test_milestones_can_only_gain_evidence():
    observed = {"status": "unresolved", "seconds": None, "observed_s": 120}
    confirmed = {"status": "certified", "seconds": 95, "observed_s": 95}
    missed = {"status": "not_reached", "seconds": None, "observed_s": None}
    pending = {"status": "unresolved", "seconds": None, "observed_s": None}
    for a, b in ((pending, observed), (pending, missed), (observed, confirmed), (confirmed, confirmed)):
        release_extension.check_milestone(a, b)
    for a, b in ((observed, missed), (observed, pending), (confirmed, observed), (missed, confirmed)):
        with pytest.raises(ValueError, match="milestone"):
            release_extension.check_milestone(a, b)


def test_old_frontier_points_need_a_real_dominator():
    run = next(row for row in read(OFFICIAL)["pareto"] if row["seconds"] < 60)
    better = run | {"run": "different", "mpjpe_mm": run["mpjpe_mm"] * 0.9}
    added, lost = release_extension.frontier_changes([run], [better])
    assert added[0]["run"] == "different"
    assert lost[0]["run"] == run["run"] and lost[0]["dominated_by"] == added
    with pytest.raises(ValueError, match="dominat"):
        release_extension.frontier_changes([run], [better | {"seconds": run["seconds"] + 1}])
    with pytest.raises(ValueError, match="frontier"):
        release_extension.frontier_changes([run], [run | {"mpjpe_mm": 1.0}])


def test_a_smaller_common_set_can_change_means_but_not_existing_pair_outcomes():
    first = read(OFFICIAL.with_suffix("") / "conditions.json")
    second = deepcopy(first)
    run = next(iter(first["runs"]))
    second["runs"][run]["nominal"]["mpjpe_mm"] -= 0.0001
    with pytest.raises(ValueError, match="unchanged"):
        release_extension.common_shift(first, second, 2)
    second["common"] -= 1
    assert release_extension.common_shift(first, second, 2) == pytest.approx(0.0001)
    for bad in (first["common"] + 1, first["common"] - 3):
        with pytest.raises(ValueError, match="common"):
            release_extension.common_shift(first, second | {"common": bad}, 2)
    second["runs"][run]["dr"]["lost"] += 1
    with pytest.raises(ValueError, match="outcomes"):
        release_extension.common_shift(first, second, 2)


def test_removing_motions_cannot_increase_the_sum_of_errors():
    first = read(OFFICIAL.with_suffix("") / "conditions.json")
    second = deepcopy(first)
    second["common"] -= 1
    run = next(iter(first["runs"]))
    second["runs"][run]["delay20"]["root_xy_cm"] += 0.05
    with pytest.raises(ValueError, match="sum"):
        release_extension.common_shift(first, second, 1)


def test_new_quality_evidence_preserves_the_earlier_nominal_measurement():
    check = {"seconds": 10, "full_nominal": True, "failure_floor": 0, "metrics": None}
    old = check | {"nominal_metrics": {"mpjpe_mm": 12.0}}
    current = check | {"metrics": {"mpjpe_mm": 12.0, "dr_failed": 4}}
    release_extension.check_history([old], [current])
    for changed in (
        check,
        current | {"seconds": 9},
        current | {"failure_floor": 1},
        current | {"metrics": {"mpjpe_mm": 11, "dr_failed": 4}},
    ):
        with pytest.raises(ValueError, match="history"):
            release_extension.check_history([old], [changed])
