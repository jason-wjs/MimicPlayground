import json

import pytest

from mimicplayground import research
from mimicplayground.evaluate import PROTOCOL, aggregate, save
from mimicplayground.research_cohort import paired_cohort
from mimicplayground.research_pair import paired_trial


def trial(root, step, weight, *, seed=0, extra_flag=0):
    folder = root / "eval" / f"ckpt_{step:06d}.npz" / "probe32"
    folder.mkdir(parents=True)
    (root / "weights").mkdir(exist_ok=True)
    identity = {"fixture_sha256": "ref", "states": "st", "revision": "test"}
    info = {
        **identity,
        "seed": seed,
        "iterations": 6000,
        "status": "completed",
        "scope": "bones129k",
        "method": "xmimic",
        "protocol": research.PROTOCOL,
        "commit": "git",
        "gpu": "H100",
    }
    save(root / "run.json", info)
    save(
        root / "weights/args.json",
        {
            "log_dir": str(root),
            "bones_store": "store",
            "w_q_track": weight,
            "seed": seed,
            "iterations": 6000,
            "term_pen": extra_flag,
        },
    )
    records = [
        {"file": f"ckpt_{i:06d}.npz", "seconds": 100 * (i // 3000), "sha256": f"ck-{i}"} for i in (3000, 6000)
    ]
    save(root / "checkpoints.json", records)
    policy = f"policy-{weight}-{step}"
    save(folder.parent / "export.json", {**records[step // 3000 - 1], "policy_sha256": policy})
    metrics = [
        {
            "failed": bool(i and weight),
            "steps": 10,
            "progress": 1,
            "contact_pairs": 0,
            "foot_slide_cm_s": None,
            "mpjpe_mm": 20 - weight + 100 * i,
            "joint_mae_deg": 3,
            "root_xy_cm": 5,
            "target_rate_rad_s": 1,
            "saturation": 0.1,
        }
        for i in range(2)
    ]
    save(
        folder / "summary.json",
        {
            **identity,
            "profiles": {"nominal": aggregate(metrics)},
            "count": 2,
            "scope": "subset",
            "split": "quick",
            "policy_sha256": policy,
            "protocol": PROTOCOL,
        },
    )
    (folder / "clips.jsonl").write_text(
        "".join(json.dumps({"id": i, "nominal": m}) + "\n" for i, m in enumerate(metrics))
    )
    return folder


def test_single_change_uses_common_success(tmp_path):
    before = trial(tmp_path / "base", 6000, 0.0)
    after = trial(tmp_path / "new", 6000, 0.3)
    result = paired_trial(before, after)
    assert result["change"] == {"w_q_track": [0.0, 0.3]}
    row = result["profiles"]["nominal"]
    assert row["failed_delta"] == 1
    assert row["common_success"] == 1
    assert row["mpjpe_change_mm"]["median"] == pytest.approx(-0.3)
    assert row["mpjpe_change_mm"]["improved"] == 1
    assert row["mpjpe_change_mm"]["worsened"] == 0
    assert row["delta"]["mpjpe_mm"] == pytest.approx(-0.3)
    assert "foot_slide_cm_s" not in row["delta"]


@pytest.mark.parametrize("step,seed,flag", [(6000, 1, 0), (3000, 0, 0), (6000, 0, 1)])
def test_reject_mixed_changes(tmp_path, step, seed, flag):
    baseline = trial(tmp_path / "a", 6000, 0)
    candidate = trial(tmp_path / "b", step, 0.3, seed=seed, extra_flag=flag)
    with pytest.raises(ValueError):
        paired_trial(baseline, candidate)


def test_trajectory_checks_export_binding(tmp_path):
    before = trial(tmp_path / "one", 3000, 0.3)
    after = trial(tmp_path / "one", 6000, 0.3)
    assert paired_trial(before, after)["change"] == {"updates": [3000, 6000]}
    manifest = after.parent / "export.json"
    save(manifest, json.loads(manifest.read_text()) | {"policy_sha256": "different"})
    with pytest.raises(ValueError, match="linked"):
        paired_trial(before, after)


def test_stress_cost_uses_intersection_across_policies_and_profiles(tmp_path):
    baseline = trial(tmp_path / "base", 6000, 0.0)
    candidate = trial(tmp_path / "candidate", 6000, 0.3)
    # The candidate fails the second nominal trial but completes both delayed trials.
    # The delayed result of that second trial must not enter the stress penalty.
    for path, costs in ((baseline, [3.0, 80.0]), (candidate, [4.0, 100.0])):
        source = path / "clips.jsonl"
        rows = [json.loads(line) for line in source.read_text().splitlines()]
        for r, cost in zip(rows, costs, strict=True):
            r["delay20"] = {**r["nominal"], "failed": False, "mpjpe_mm": r["nominal"]["mpjpe_mm"] + cost}
        source.write_text("".join(json.dumps(r) + "\n" for r in rows))
        info = json.loads((path / "summary.json").read_text())
        info["profiles"]["delay20"] = aggregate([r["delay20"] for r in rows])
        save(path / "summary.json", info)
    item = paired_trial(baseline, candidate)["profiles"]["delay20"]
    assert item["common_success"] == 2
    assert item["mpjpe_change_mm"]["median"] == pytest.approx(10.2)
    assert item["mpjpe_change_mm"]["worst"] == pytest.approx(19.7)
    assert item["excess_mpjpe_mm"] == {"common_success": 1, "baseline": 3.0, "candidate": 4.0, "delta": 1.0}


def test_pair_accepts_matched_hard_start_curriculum(tmp_path):
    runs = [trial(tmp_path / name, 6000, 0.0) for name in ("control", "hard")]
    phases = ["0:0.3,850:0.2", "0:0.3,850:0.4"]
    for path, phase in zip(runs, phases, strict=True):
        cfg = path.parents[2] / "weights/args.json"
        save(cfg, json.loads(cfg.read_text()) | {"practice_moments": phase})
    assert paired_trial(*runs)["change"] == {"practice_moments": phases}


def cohort_pair(tmp_path, seed, *, extra_flag=0):
    return tuple(
        trial(tmp_path / f"{label}-{seed}", 6000, weight, seed=seed, extra_flag=extra_flag)
        for label, weight in (("a", 0), ("b", 0.3))
    )


def test_cohort_uses_matched_seed_changes_and_keeps_failure_counts(tmp_path):
    pairs = [cohort_pair(tmp_path, seed) for seed in (2, 1, 3)]
    result = paired_cohort(pairs)
    assert result["seeds"] == [1, 2, 3]
    assert [row["seed"] for row in result["trials"]] == result["seeds"]
    row = result["summary"]["nominal"]
    assert row["common_success"] == [1, 1, 1]
    assert row["failed_delta"] == [1, 1, 1]
    assert row["median_delta"]["mpjpe_mm"] == pytest.approx(-0.3)
    assert "foot_slide_cm_s" not in row["median_delta"]


def test_cohort_checks_replicates_and_training_settings(tmp_path):
    first = cohort_pair(tmp_path, 1)
    with pytest.raises(ValueError, match="distinct"):
        paired_cohort([first, first])
    with pytest.raises(ValueError, match="distinct"):
        paired_cohort([first])
    with pytest.raises(ValueError, match="settings"):
        paired_cohort([first, cohort_pair(tmp_path, 2, extra_flag=1)])


def test_cohort_detects_changed_raw_motion_set_across_seeds(tmp_path):
    first = cohort_pair(tmp_path, 1)
    second = cohort_pair(tmp_path, 2)
    for folder in second:
        clips = folder / "clips.jsonl"
        rows = [json.loads(line) for line in clips.read_text().splitlines()]
        rows[0]["id"] = 5
        clips.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="settings"):
        paired_cohort([first, second])
