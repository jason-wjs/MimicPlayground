import json
import shutil
import sys
from pathlib import Path

import pytest

from mimicplayground import boards, cli, dashboard, full, release_check, replay_archive, report
from mimicplayground.catalog import BONES, FULL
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


def test_public_replay_inventory_matches_the_actual_cohort(release):
    root = release.parents[1]
    runs = read(release / "dataset_manifest.json")["runs"]
    n = len(runs)
    data = {
        "schema": "replay-inventory-v1",
        "runs": n,
        "checkpoints": n,
        "files": 25 * n,
        "linked_files": 5 * n,
        "bytes": 10000 * n,
        "copied_bytes": 500 * n,
        "replays": n,
        "stages": {"final": n},
        "inventory_sha256": "b" * 64,
        "policies_sha256": replay_archive.policy_digest(runs),
    }
    path = release.parent / "comparison-replays.json"
    assert release_check.verify(root)["replay_snapshots"] == 0
    save(path, data)
    assert release_check.verify(root)["replay_snapshots"] == n
    for change in [
        {"runs": n + 1},
        {"linked_files": True},
        {"bytes": 0},
        {"copied_bytes": 10001 * n},
        {"replays": n + 1},
        {"stage_paths": []},
        {"stages": {"nominal": n}},
        {"inventory_sha256": "z" * 64},
        {"policies_sha256": "a" * 64},
    ]:
        save(path, data | change)
        with pytest.raises(ValueError, match="replay inventory"):
            release_check.verify(root)


def _refresh(root):
    view = root / "rebuilt.html"
    dashboard.build(out=view, **dashboard.release_inputs(root))
    view.replace(root / "index.html")


@pytest.fixture
def one_full_policy(release):
    """Exercise a second scope with one failed policy and no reference or frontier."""
    root = release.parents[1]
    path = root / "full_official_g1_v1/comparison"
    path.mkdir(parents=True)
    label = "example-official-s1"
    original = read(release / "dataset_manifest.json")
    manifest = original | {
        "protocol": FULL.protocol,
        "revision": FULL.revision,
        "scope": FULL.scope,
        "clips": FULL.clips,
        "frames": FULL.frames,
        "milestones": FULL.milestones,
        "states": full.STATES_SHA,
        "fixture_sha256": full.FIXTURE_SHA,
        "index_sha256": full.INDEX_SHA,
        "ordered_names_sha256": full.NAMES_SHA,
        "baseline": None,
        "runs": {label: original["runs"]["partymimic-official-s1"]},
    }
    manifest.pop("frontier_schema", None)
    manifest.pop("first_passes", None)
    row = next(
        r for r in read(release.with_suffix(".json"))["fixed_budget"] if r["run"] == "partymimic-official-s1"
    )
    row.update(method="example", run=label, count=FULL.clips, scope=FULL.scope)
    for prefix in ("", "delay20_", "dr_"):
        row[prefix + "steps"] = FULL.frames - FULL.clips - 100
    row["dr_drop_pp"] = (row["dr_failed"] - row["failed"]) * 100 / FULL.clips
    table = boards.boards([[row]]) | {"scope": FULL.scope}
    assert table["pareto"] == []
    save(path.with_suffix(".json"), table)
    save(path / "dataset_manifest.json", manifest)
    save(path / "pareto.json", [])
    save(path / "paired.json", {})
    report.write_csv(path / "fixed_budget.csv", [row])
    report.write_csv(path / "speedrun.csv", [report.speed_row(r) for r in table["speedrun"]])
    _refresh(root)
    return path


def test_two_library_release_accepts_a_single_incomplete_coverage_policy(one_full_policy):
    count = release_check.verify(one_full_policy.parents[1])
    assert count["groups"] == 2 and count["runs"] > 1


@pytest.mark.parametrize(
    "key", ["index_sha256", "ordered_names_sha256", "states", "fixture_sha256", "revision", "init"]
)
def test_rejects_a_full_result_with_a_bones_motion_binding_even_after_rebuild(one_full_policy, key):
    path = one_full_policy / "dataset_manifest.json"
    root = one_full_policy.parents[1]
    bones = read(root / "official_g1_v1/comparison/dataset_manifest.json")
    manifest = read(path)
    manifest[key] = "raw" if key == "init" else bones[key]
    save(path, manifest)
    _refresh(root)
    with pytest.raises(ValueError, match="dataset_manifest"):
        release_check.verify(root)


@pytest.fixture
def unpaired_manifest(release):
    """Model a report built without --paired-conditions, including its manifest."""
    path = release / "dataset_manifest.json"
    manifest = read(path)
    manifest.pop("first_passes", None)
    (release / "conditions.json").unlink()
    return path, manifest


@pytest.mark.parametrize("key", ["fixture_sha256", "states", "revision", "init", "xml_sha256"])
def test_release_checks_bones_identity_without_a_secondary_digest(release, unpaired_manifest, key):
    path, manifest = unpaired_manifest
    assert manifest["protocol"] == BONES.protocol
    manifest[key] = "short" if key == "xml_sha256" else "e" * 64
    save(path, manifest)
    root = release.parents[1]
    _refresh(root)
    with pytest.raises(ValueError, match="dataset_manifest"):
        release_check.verify(root)


def test_public_bones_revision_keeps_its_own_state_and_fixture_digests(release, unpaired_manifest):
    path, manifest = unpaired_manifest
    manifest.update(revision=BONES.revision, states="d" * 64, fixture_sha256="e" * 64)
    save(path, manifest)
    root = release.parents[1]
    _refresh(root)
    assert release_check.verify(root)["groups"] == 1
    save(path, manifest | {"states": "bad"})
    with pytest.raises(ValueError, match="dataset_manifest"):
        release_check.verify(root)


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
