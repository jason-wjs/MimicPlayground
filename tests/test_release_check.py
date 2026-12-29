import json
import shutil
import sys
from pathlib import Path

import pytest

from mimicplayground import cli, dashboard, release_check
from mimicplayground.compare import read
from mimicplayground.evaluate import save

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"


@pytest.fixture
def release(tmp_path):
    # Keep an entire official comparison, but no private stores or other public studies.
    dest = tmp_path / "official_g1_v1"
    dest.mkdir()
    for name in ("comparison.json", "comparison"):
        src = ROOT / dest.name / name
        (shutil.copytree if src.is_dir() else shutil.copyfile)(src, dest / name)
    dashboard.build(out=tmp_path / "index.html", **dashboard.release_inputs(tmp_path))
    return dest / "comparison"


def test_cli_rechecks_derived_files_from_public_inputs(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["mplay", "verify-results", str(ROOT)])
    cli.main()
    result = json.loads(capsys.readouterr().out)
    assert result["groups"] == len(dashboard.release_inputs(ROOT)["paths"])
    assert result["runs"] == result["verified_traces"] >= 20
    assert result["frontier_points"] >= 4
    assert result["seed_pairs"] >= 6
    assert len(result["explorer_sha256"]) == 64
    assert str(ROOT) not in str(result)


@pytest.mark.parametrize("name", ["fixed_budget.csv", "speedrun.csv", "pareto.json", "dataset_manifest.json"])
def test_rejects_stale_or_missing_public_downloads(release, name):
    path = release / name
    if name.endswith(".csv"):
        rows = path.read_text().splitlines()
        path.write_text("\n".join(rows[:-1]) + "\n")
    elif name == "pareto.json":
        save(path, [])
    else:
        path.unlink()
    with pytest.raises(ValueError, match=name):
        release_check.verify(release.parents[1])


def test_verification_checks_the_explorer_without_overwriting_it(release):
    root = release.parents[1]
    assert release_check.verify(root)["verified_traces"] == 0
    path = root / "index.html"
    path.write_text("old preview")
    with pytest.raises(ValueError, match="index.html"):
        release_check.verify(root)
    assert path.read_text() == "old preview"


@pytest.mark.parametrize("change", ["failure", "regression", "transition", "eligibility", "improvement"])
def test_recomputes_paired_decisions_and_cross_checks_denominators(release, change):
    path = release / "paired.json"
    pairs = read(path)
    candidate = pairs["xmimic"]
    trial = candidate["seeds"][0]
    if change == "failure":
        trial["failed"] += 1
    elif change == "regression":
        trial["regressions"].append("mpjpe_mm")
    elif change == "transition":
        trial["profiles"]["dr"]["recovered"] += 1
    elif change == "eligibility":
        candidate["eligible"] = not candidate["eligible"]
    else:
        trial["improved"].append("speed")
    save(path, pairs)
    with pytest.raises(ValueError, match="paired.json"):
        release_check.verify(release.parents[1])


def test_frontier_defends_against_a_manually_edited_metric_or_missing_point(release):
    data = read(release.with_suffix(".json"))
    latest = next(row for row in data["pareto"] if row in data["fixed_budget"])
    latest["mpjpe_mm"] += 1
    with pytest.raises(ValueError, match="frontier"):
        release_check.frontier(data)
    data["pareto"].remove(latest)
    with pytest.raises(ValueError, match="frontier"):
        release_check.frontier(data)


def test_historical_trace_must_support_the_certified_save(release):
    root = release.parents[1]
    target = root / "g1_dev_v1"
    target.mkdir()
    data = read(ROOT / target.name / "bones129k.json")
    item = next(p for p in data["runs"] if (p["method"], p["seed"], p["recipe"]) == ("xmimic", 1, "official"))
    earlier = next(p for p in item["nominal_trace"] if p["failure_floor"] > 0)
    earlier["failure_floor"] = 0
    earlier["full_nominal"] = False
    save(target / "bones129k.json", data)
    with pytest.raises(ValueError, match="milestone"):
        release_check.verify(root)


@pytest.mark.parametrize(
    "fault", ["contact_count", "shared_steps", "progress", "seed", "declared", "invalid"]
)
def test_paired_metrics_on_shared_successes_must_be_consistent(release, fault):
    pairs = read(release / "paired.json")
    trial = pairs["xmimic"]["seeds"][0]
    metrics = trial["profiles"]["delay20"]["paired"]["candidate"]
    if fault == "contact_count":
        metrics["contact_clips"] += 1
    elif fault == "shared_steps":
        metrics["steps"] += 1
    elif fault == "seed":
        trial["seed"] = True
    elif fault == "declared":
        pairs["xmimic"]["eligible"] = 0
    elif fault == "invalid":
        metrics["root_xy_cm"] = -1
    else:
        metrics["progress"] = 0.95
    with pytest.raises(ValueError, match="paired.json"):
        release_check._pairs(read(release.with_suffix(".json")), "partymimic", pairs)


def test_silent_removal_of_comparator_needs_a_consistent_manifest(release):
    with pytest.raises(ValueError, match="baseline"):
        release_check._pairs(read(release.with_suffix(".json")), "absent", {})


@pytest.mark.parametrize(
    "key", ["steps", "progress", "delay20_steps", "dr_drop_pp", "p99_ms", "contact_clips"]
)
def test_rejects_impossible_rollout_totals_even_if_the_page_was_regenerated(release, key):
    row = read(release.with_suffix(".json"))["fixed_budget"][0]
    row[key] = 0 if key in ("progress", "p99_ms") else 123_000_000
    with pytest.raises(ValueError, match="replay"):
        release_check._rollout(row, release_check.BONES)


@pytest.mark.parametrize("key", ["policy_sha256", "adapter_sha256", "checkpoint_sha256", "replay_s"])
def test_invalid_final_checkpoint_provenance_cannot_pass_without_a_dev_report(release, key):
    path = release / "dataset_manifest.json"
    manifest = read(path)
    manifest["runs"]["xmimic-official-s1"][key] = 0 if key == "replay_s" else "short"
    save(path, manifest)
    with pytest.raises(ValueError, match="dataset_manifest"):
        release_check.verify(release.parents[1])
