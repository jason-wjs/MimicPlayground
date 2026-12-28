"""Test anonymous reporting without access to motions, cluster files or a GPU."""

import json
import math
import sys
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
