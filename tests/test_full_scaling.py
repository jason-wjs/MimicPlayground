"""Test anonymous reporting without access to motions, cluster files or a GPU."""

import json
import math
import statistics
import sys
from itertools import product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.scaling_g1_v1 import build
from mimicplayground import data


def make_pair(seed):
    results = {}
    for scope in build.SCOPES:
        rows = {}
        for i in range(4):
            error = 1000 if seed == 0 else (10 if scope == "bones129k" else 5) + i + seed
            rows[i] = {
                "nominal": {
                    "failed": scope == "bones129k" and i == seed,
                    "steps": 1,
                    "progress": 1.0,
                    "joint_mae_deg": 2.0,
                    "root_xy_cm": 3.0,
                    "mpjpe_mm": error,
                    "foot_slide_cm_s": None,
                    "contact_pairs": 0,
                }
            }
        key = ("xmimic", "official", seed, scope, "nominal")
        results[key] = ({"updates": 1150, "checkpoint_s": 70 + seed}, rows)
    return results


def test_formal_statistics_use_six_way_intersection_and_exclude_calibration():
    motions = [
        {"subset": "motion_decode", "source_sha256": "private-source", "qpos_sha256": str(i // 2)}
        for i in range(4)
    ]
    trials = {k: v for seed in range(4) for k, v in make_pair(seed).items()}
    report = build.summarize(motions, trials)
    assert report["diagnostic_only"] and "private-source" not in json.dumps(report)
    assert len(report["rows"]) == 8
    assert all(row["paired_clips"] == 3 and row["heldout_clips"] == 4 for row in report["rows"])
    assert [p["recovered"] for p in report["pairs"]] == [1] * 4
    assert [p["full_minus_bones_mpjpe_mm"] for p in report["pairs"]] == pytest.approx([0, -5, -5, -5])
    bones, full = report["matched"]
    assert bones["clips"] == full["clips"] == 1
    assert bones["mean_mpjpe_mm"] == 12 and full["mean_mpjpe_mm"] == 7
    assert bones["sd_mpjpe_mm"] == full["sd_mpjpe_mm"] == 1
    assert not build.summarize(motions, make_pair(1))["matched"]
    trials.pop(next(iter(trials)))
    with pytest.raises(ValueError, match="both training sets"):
        build.summarize(motions, trials)


def test_full_recipe_changes_share_successes_across_all_seeds():
    motions = [{}] * 4
    trials = {}
    for seed in range(4):
        for recipe in ("official", "budget30"):
            training, rows = make_pair(seed)["xmimic", "official", seed, "full323k", "nominal"]
            if recipe == "official":
                rows[seed]["nominal"]["failed"] = True
            else:
                rows[0]["nominal"]["mpjpe_mm"] -= seed
                for i in (1, 2, 3):
                    rows[i]["nominal"]["mpjpe_mm"] = 2000
            trials["xmimic", recipe, seed, "full323k", "nominal"] = training, rows
    result = build.recipes(motions, trials)
    assert [r["seed"] for r in result["rows"]] == [1, 2, 3]
    assert all(r["shared_clips"] == 1 and r["pair_common_success"] == 3 for r in result["rows"])
    assert all(r["pair_recovered"] == 1 and r["pair_lost"] == 0 for r in result["rows"])
    assert [r["budget30_minus_official_mpjpe_mm"] for r in result["rows"]] == [-1, -2, -3]
    assert result["matched"][0]["mean_budget30_minus_official_mpjpe_mm"] == -2
    assert result["matched"][0]["sd_budget30_minus_official_mpjpe_mm"] == 1
    key = ("xmimic", "budget30", 3, "full323k", "nominal")
    trials[key][1][0]["nominal"]["failed"] = True
    assert build.recipes(motions, trials)["matched"][0]["mean_official_mpjpe_mm"] is None
    trials.pop(key)
    with pytest.raises(ValueError, match="both Full-323K recipes"):
        build.recipes(motions, trials)


def test_nabla_recipe_snapshot_preserves_script_differences_and_six_policy_support():
    trials = {}
    for seed in build.SEEDS:
        for recipe in ("official", "budget30"):
            for profile in build.PROFILES:
                training, rows = make_pair(seed)["xmimic", "official", seed, "bones129k", "nominal"]
                for i, row in rows.items():
                    metric = row[profile] = row.pop("nominal")
                    metric["failed"] = recipe == "official" and i == seed
                    if recipe == "budget30":
                        metric["mpjpe_mm"] = 7 if i == 0 else 1000
                training["revisions"] = {
                    "adapter_sha256": ("a" if recipe == "official" else "b") * 64,
                    "nabla_train_sha256": ("c" if recipe == "official" else "d") * 64,
                    "nabla_adapter_sha256": "e" * 64,
                    "nabla_cache_sha256": "f" * 64,
                }
                trials["nablamimic", recipe, seed, "bones129k", profile] = training, rows
    result = build.nabla_recipes([{}] * 4, trials)
    assert result["diagnostic_only"] and not result["timing_eligible"]
    assert not result["same_launcher"] and not result["same_training_script"]
    assert result["same_motion_cache"] and result["same_residual_adapter"]
    assert len(result["rows"]) == 9 and len(result["matched"]) == 3
    assert all(row["training_set"] == "bones129k" and row["shared_clips"] == 1 for row in result["rows"])
    assert all(row["pair_recovered"] == 1 and row["pair_lost"] == 0 for row in result["rows"])
    assert result["matched"][0]["mean_official_mpjpe_mm"] == 12
    assert result["matched"][0]["mean_budget30_mpjpe_mm"] == 7
    assert "e" * 64 not in json.dumps(result)
    key = ("nablamimic", "official", 1, "bones129k", "nominal")
    for (_, recipe, *_), (training, _) in trials.items():
        if recipe == "official":
            training["revisions"]["nabla_cache_sha256"] = "1" * 64
    with pytest.raises(ValueError, match="motion cache"):
        build.nabla_recipes([{}] * 4, trials)
    trials[key][0]["revisions"]["nabla_train_sha256"] = None
    with pytest.raises(ValueError, match="Missing"):
        build.nabla_recipes([{}] * 4, trials)
    trials[key][0]["revisions"]["nabla_train_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="revision"):
        build.nabla_recipes([{}] * 4, trials)
    trials.pop(key)
    with pytest.raises(ValueError, match="NablaMimic"):
        build.nabla_recipes([{}] * 4, trials)


def test_cohort_requires_all_methods_and_one_shared_support_per_profile():
    motions = [{"subset": "motion_decode", "source_sha256": "same", "qpos_sha256": str(i)} for i in range(4)]
    trials = {}
    for method_id, method in enumerate(build.METHODS):
        for seed in build.SEEDS:
            for profile in build.PROFILES:
                training, rows = make_pair(seed)["xmimic", "official", seed, "full323k", "nominal"]
                for i, r in rows.items():
                    m = r.pop("nominal")
                    m["failed"] = profile == "nominal" and i == method_id
                    m["mpjpe_mm"] = seed + method_id if i == 3 else 1000
                    r[profile] = m
                trials[method, "official", seed, "bones129k", profile] = (training, rows)
    report = build.cohort(motions, trials)
    assert report["scope"] == "unseen_sources" and report["diagnostic_only"]
    assert len(report["rows"]) == 27 and len(report["matched"]) == 9
    for row in report["matched"]:
        if row["profile"] == "nominal":
            assert row["shared_clips"] == 1
            assert row["mean_shared_mpjpe_mm"] == 2 + build.METHODS.index(row["method"])
            assert row["sd_shared_mpjpe_mm"] == 1
            assert row["heldout_failed"] == 3
        else:
            assert row["shared_clips"] == 4 and row["heldout_failed"] == 0
    key = next(iter(trials))
    trial = trials.pop(key)
    with pytest.raises(ValueError, match="all three methods"):
        build.cohort(motions, trials)
    trials[key[0], "budget30", *key[2:]] = trial
    with pytest.raises(ValueError, match="exactly one"):
        build.cohort(motions, trials)


def test_four_method_cohort_is_explicit_complete_and_bones_only():
    motions = [{"subset": "100style", "source_sha256": str(i), "qpos_sha256": str(i)} for i in range(4)]
    trials = {}
    for method in build.FOUR_METHODS:
        for seed in build.SEEDS:
            for profile in build.PROFILES:
                training, rows = make_pair(seed)["xmimic", "official", seed, "full323k", "nominal"]
                for i, row in rows.items():
                    metric = row.pop("nominal")
                    metric["failed"] = method == "nablamimic" and seed == 3 and i == 0
                    row[profile] = metric
                trials[method, "budget30", seed, "bones129k", profile] = (training, rows)
    baseline = build.cohort(motions, {k: v for k, v in trials.items() if k[0] in build.METHODS})
    result = build.cohort(motions, trials, four=True)
    assert result["schema"] == baseline["schema"] and result["methods"] == list(build.FOUR_METHODS)
    assert len(result["rows"]) == 36 and len(result["matched"]) == 12
    assert all(r["shared_clips"] == 3 for r in result["rows"])
    assert all(r["shared_clips"] == 4 for r in baseline["rows"])
    with pytest.raises(ValueError, match="all three methods"):
        build.cohort(motions, trials)
    with pytest.raises(ValueError, match="requires BONES-SEED"):
        build.cohort(motions, {(*k[:3], "full323k", k[-1]): v for k, v in trials.items()}, four=True)
    trials.pop(("nablamimic", "budget30", 2, "bones129k", "dr"))
    with pytest.raises(ValueError, match="all four methods"):
        build.cohort(motions, trials, four=True)


def test_checkpoint_binding_rejects_corruption_and_ineligible_timing(tmp_path):
    info = {
        **build.TRAINING["bones129k"],
        "scope": "bones129k",
        "method": "xmimic",
        "seed": 1,
        "recipe": "official",
        "status": "completed",
        "budget_s": 1800,
        "gpu": "NVIDIA H100 80GB HBM3, 81559, private-id",
        "commit": "private-revision",
    }
    (tmp_path / "run.json").write_text(json.dumps(info))
    name = "ckpt_001150.npz"
    weights = tmp_path / "weights" / name
    weights.parent.mkdir()
    weights.write_bytes(b"checkpoint")
    record = {"file": name, "sha256": data.sha(weights), "seconds": 81.2}
    checks = tmp_path / "checkpoints.json"
    checks.write_text(json.dumps([record]))
    folder = tmp_path / "eval" / name
    folder.mkdir(parents=True)
    policy, check = folder / "policy.onnx", folder / "policy.check.npz"
    policy.write_bytes(b"policy")
    check.write_bytes(b"check")
    export = record | {"policy_sha256": data.sha(policy), "check_sha256": data.sha(check)}
    (folder / "export.json").write_text(json.dumps(export))
    assert build.checkpoint(tmp_path)[-1] == {"updates": 1150, "checkpoint_s": 81.2}
    implementations = {}
    build.checkpoint(tmp_path, implementations=implementations)
    (tmp_path / "run.json").write_text(json.dumps(info | {"external_adapter_sha256": "other"}))
    with pytest.raises(ValueError, match="external adapter"):
        build.checkpoint(tmp_path)
    changed = info | {"full_loader_sha256": "other", "seed": 2}
    (tmp_path / "run.json").write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="motion representation"):
        build.checkpoint(tmp_path, implementations=implementations)
    (tmp_path / "run.json").write_text(
        json.dumps(changed | build.TRAINING["full323k"] | {"scope": "full323k"})
    )
    build.checkpoint(tmp_path, implementations=implementations)
    (tmp_path / "run.json").write_text(json.dumps(info | {"method": "nablamimic"}))
    with pytest.raises(ValueError, match="training identity"):
        build.checkpoint(tmp_path)
    (tmp_path / "run.json").write_text(json.dumps(info | {"method": "nablamimic", "seed": 0}))
    with pytest.raises(ValueError, match="training identity"):
        build.checkpoint(tmp_path, allow_nabla=True)
    (tmp_path / "run.json").write_text(json.dumps(info))
    check.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Export"):
        build.checkpoint(tmp_path)
    checks.write_text(json.dumps([record, record]))
    with pytest.raises(ValueError, match="timing"):
        build.checkpoint(tmp_path)
    checks.write_text(json.dumps([record | {"seconds": 1801}]))
    with pytest.raises(ValueError, match="timing"):
        build.checkpoint(tmp_path)
    (tmp_path / "run.json").write_text(json.dumps(info | {"method": "mimicnow"}))
    check.write_bytes(b"check")
    (folder / "export.json").write_text(json.dumps(export | {"file": "final.pt"}))
    folder.rename(folder.with_name("final.pt"))
    weights.rename(weights.with_name("final.pt"))
    checks.write_text(json.dumps([record | {"file": "final.pt"}]))
    assert build.checkpoint(tmp_path)[-1]["updates"] is None
    timing = {
        "checkpoint_path": "private/original/weights/final.pt",
        "seed": 1,
        "iteration": 240,
        "deadline_s": 900,
        "process_to_checkpoint_s": 81.1,
    }
    path = weights.with_name("timing.json")
    path.write_text(json.dumps(timing))
    assert build.checkpoint(tmp_path)[-1]["updates"] == 240
    path.write_text(json.dumps(timing | {"seed": 2}))
    with pytest.raises(ValueError, match="MimicNow timing"):
        build.checkpoint(tmp_path)


def test_public_artifact_is_anonymous_and_pair_counts_reconcile():
    text = Path(build.__file__).with_name("summary.json").read_text()
    assert not any(token in text for token in ("/", "\\", "@", "GPU-", "ckpt_", "policy_sha256"))
    result = json.loads(text)
    assert result["diagnostic_only"] is True and result["split"] == "all296"
    assert result["selection_sha256"] == build.held.SELECTION_SHA
    assert result["xml_sha256"] == build.XML_SHA
    keys = ("method", "recipe", "seed", "profile")
    rows = {}
    for row in result["rows"]:
        key = tuple(row[k] for k in keys) + (row["training_set"],)
        assert key not in rows
        rows[key] = row
        assert row["heldout_clips"] == 296 and row["heldout_qpos_groups"] == 290
        assert 0 < row["checkpoint_s"] <= 1800
        assert row["heldout_success"] == pytest.approx(1 - row["heldout_failed"] / 296)
        assert all(
            type(v) in (int, float) and math.isfinite(v) and v >= 0
            for k, v in row.items()
            if k not in (*keys, "training_set") and v is not None
        )
    assert rows.keys() == set(
        product(build.METHODS, ("official", "budget30"), (0, *build.SEEDS), build.PROFILES, build.SCOPES)
    )
    assert len(rows) == 2 * len(result["pairs"])
    for pair in result["pairs"]:
        key = tuple(pair[k] for k in keys)
        a, b = (rows[key + (scope,)] for scope in build.SCOPES)
        assert a["paired_clips"] == b["paired_clips"] == pair["common_success"]
        assert a["heldout_failed"] == pair["common_failed"] + pair["recovered"]
        assert b["heldout_failed"] == pair["common_failed"] + pair["lost"]
        assert pair["common_success"] + pair["common_failed"] + pair["recovered"] + pair["lost"] == 296
        if pair["common_success"]:
            assert pair["full_minus_bones_mpjpe_mm"] == pytest.approx(
                b["paired_mpjpe_mm"] - a["paired_mpjpe_mm"]
            )
    for entry in result["matched"]:
        assert entry["seeds"] == [1, 2, 3]
        for seed in entry["seeds"]:
            for scope in build.SCOPES:
                row = rows[entry["method"], entry["recipe"], seed, entry["profile"], scope]
                assert entry["clips"] <= row["paired_clips"]


@pytest.mark.parametrize("file", ["recipes.json", "nabla_recipes.json"])
def test_recipe_report_rebuilds_seed_deltas_without_private_artifacts(file):
    text = Path(build.__file__).with_name(file).read_text()
    assert not any(token in text for token in ("/", "\\", "@", "GPU-", "ckpt_", "policy_sha256"))
    result = json.loads(text)
    assert result["diagnostic_only"] and result["selection_sha256"] == build.held.SELECTION_SHA
    assert len(result["rows"]) == 3 * len(result["matched"]) > 0
    for item in result["matched"]:
        rows = [r for r in result["rows"] if all(r[k] == item[k] for k in ("method", "profile"))]
        assert [r["seed"] for r in rows] == item["seeds"] == [1, 2, 3]
        key = "budget30_minus_official_mpjpe_mm"
        for row in rows:
            assert row["shared_clips"] == item["shared_clips"] <= row["pair_common_success"]
            assert row["official_failed"] == row["pair_common_failed"] + row["pair_recovered"]
            assert row["budget30_failed"] == row["pair_common_failed"] + row["pair_lost"]
            if item["shared_clips"]:
                assert row[key] == pytest.approx(row["budget30_mpjpe_mm"] - row["official_mpjpe_mm"])
        if item["shared_clips"]:
            assert item[f"mean_{key}"] == pytest.approx(statistics.mean(r[key] for r in rows))
            assert item[f"sd_{key}"] == pytest.approx(statistics.stdev(r[key] for r in rows))


def test_nabla_schedule_diagnostic_matches_the_measured_policies_in_both_cohorts():
    root = Path(build.__file__).parent
    d = json.loads((root / "nabla_recipes.json").read_bytes())
    assert d["same_motion_cache"] and d["same_residual_adapter"] and not d["timing_eligible"]
    assert not d["same_launcher"] and not d["same_training_script"]
    assert len(d["rows"]) == 9
    for recipe in ("official", "budget30"):
        group = json.loads((root / f"cohorts/bones129k-{recipe}-four.json").read_bytes())
        measured = {(r["seed"], r["profile"]): r for r in group["rows"] if r["method"] == "nablamimic"}
        for row in d["rows"]:
            ref = measured[row["seed"], row["profile"]]
            assert row[recipe + "_failed"] == ref["heldout_failed"]
            assert row[recipe + "_checkpoint_s"] == ref["checkpoint_s"]
            assert row[recipe + "_updates"] == ref["updates"]


def test_published_cohorts_cover_the_same_policies_per_profile():
    root = Path(build.__file__).parent
    paths = list((root / "cohorts").glob("*.json"))
    assert {path.stem for path in paths} == {
        f"{scope}-{recipe}{suffix}"
        for scope in build.SCOPES
        for recipe in ("official", "budget30")
        for suffix in (("", "-four") if scope == "bones129k" else ("",))
    }
    summary = json.loads((root / "summary.json").read_bytes())
    keys = ("training_set", "recipe", "method", "seed", "profile")
    lookup = {tuple(row[k] for k in keys): row for row in summary["rows"]}
    for path in paths:
        text = path.read_text()
        assert not any(token in text for token in ("/", "\\", "@", "GPU-", "ckpt_", "policy_sha256"))
        result = json.loads(text)
        assert result["scope"] == "unseen_sources" and result["diagnostic_only"]
        four = path.stem.endswith("-four")
        methods = build.FOUR_METHODS if four else build.METHODS
        assert result["methods"] == list(methods)
        assert not four or result["training_set"] == "bones129k"
        assert path.stem == f"{result['training_set']}-{result['recipe']}" + ("-four" if four else "")
        assert len(result["rows"]) == 9 * len(methods) and len(result["matched"]) == 3 * len(methods)
        for row in result["rows"]:
            if row["method"] in build.METHODS:
                reference = lookup[tuple(row[k] for k in keys)]
                for key in ("heldout_clips", "heldout_failed", "heldout_success", "checkpoint_s", "updates"):
                    assert row[key] == reference[key]
        if four:
            original = json.loads(path.with_name(path.name.replace("-four", "")).read_text())
            rows = {(r["profile"], r["method"], r["seed"]): r for r in result["rows"]}
            for source in original["rows"]:
                row = rows[source["profile"], source["method"], source["seed"]]
                assert row["shared_clips"] <= source["shared_clips"]
                assert all(row[k] == v for k, v in source.items() if not k.startswith("shared_"))
        for profile in build.PROFILES:
            rows = [r for r in result["rows"] if r["profile"] == profile]
            assert len({r["shared_clips"] for r in rows}) == 1
            for method in methods:
                group = [r for r in rows if r["method"] == method]
                assert [r["seed"] for r in group] == [1, 2, 3]
                (item,) = [r for r in result["matched"] if r["profile"] == profile and r["method"] == method]
                assert item["heldout_rollouts"] == 888
                assert item["heldout_failed"] == sum(r["heldout_failed"] for r in group)
                assert item["shared_clips"] == group[0]["shared_clips"]
                assert item["median_checkpoint_s"] == statistics.median(r["checkpoint_s"] for r in group)
                if item["shared_clips"]:
                    values = [r["shared_mpjpe_mm"] for r in group]
                    assert item["mean_shared_mpjpe_mm"] == pytest.approx(statistics.mean(values))
                    assert item["sd_shared_mpjpe_mm"] == pytest.approx(statistics.stdev(values))
