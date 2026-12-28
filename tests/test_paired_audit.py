import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from mimicplayground import paired_audit as audit
from mimicplayground.robots import robot


def test_public_audit_has_all_intervals_and_excludes_private_sources():
    path = Path("benchmarks/paired304k_v1/data.json")
    public = path.read_text()
    result = json.loads(public)
    assert not any(s in public for s in ("/", ".npz", "source_motion", "file_sha256", "clip_id"))
    assert result["selection_sha256"] == audit.TRAIN_SHA and result["heldout_sha256"] == audit.HELDOUT_SHA
    assert result["heldout"]["recordings"] == 110
    for split, clips, distinct in (("train", 303789, 300086), ("heldout", 296, 290)):
        assert result[split]["clips"] == clips
        assert result[split]["distinct_joint_trajectories"] == distinct
        for alias in ("g1", "h2", "a3"):
            d = result["robots"][alias][split]
            assert d["steps"] == d["frames_50hz"] - clips
            assert d["steps"] == sum(s["steps"] for s in d["subsets"].values())
            assert d["same_steps_as_g1"] == (clips if alias == "g1" else 0)
            assert d["hours"] == pytest.approx(d["steps"] / 180000)
            assert d["distinct_poses"] <= distinct


def test_equal_intervals_do_not_imply_equal_retargeted_time():
    q = np.array([10, 20, 30])
    b = np.array([10, 22, 32])
    result = audit.timing(b, q)
    assert result["same_steps_as_g1"] == 1 and result["steps"] == 64
    assert result["relative_to_g1"] == pytest.approx(64 / 60)
    assert result["median_clip_ratio"] == pytest.approx(32 / 30)
    assert result["hours"] == pytest.approx(64 / 180000)
    for other in ([10, 30], [0, 1, 2], []):
        with pytest.raises(ValueError):
            audit.timing(np.array(other), q)


def test_shared_duplicates_use_all_retargeted_trajectories():
    signatures = {"g1": ["a", "a", "a", "b"], "h2": ["w", "w", "x", "y"], "a3": ["s", "s", "s", "s"]}
    assert audit.unique_ids(signatures) == [0, 2, 3]
    with pytest.raises(ValueError):
        audit.unique_ids(signatures | {"a3": ["s"]})
    with pytest.raises(ValueError):
        audit.unique_ids({"g1": signatures["g1"]})


def test_private_shards_can_be_reaudited_without_motion_files(tmp_path):
    model = robot("g1")
    entries = [
        {"file_sha256": str(i) * 64, "pose_sha256": "c" * 64, "quat_norm_error": 0.0, "frames": 4}
        for i in range(2)
    ]
    folder = tmp_path / "train"
    folder.mkdir()
    tag = {"spec": model.spec_sha256, "batch": 2, "manifest": "pinned", "pack": True}
    proof = {
        "train": tag,
        "unique_train": 1,
        "training_files_sha256": hashlib.sha256(("0" * 64 + "1" * 64).encode()).hexdigest(),
    }
    s = folder / "000000.json"
    block = {"token": tag, "first": 0, "rows": entries}
    s.write_text(json.dumps(block))
    assert audit.poses(tmp_path, model, proof, "train", "pinned", [3, 3]) == ["c" * 64, "c" * 64]
    for field, change in (("file_sha256", "f" * 64), ("pose_sha256", "a" * 64), ("frames", 5)):
        bad = [entries[0], entries[1] | {field: change}]
        s.write_text(json.dumps(block | {"rows": bad}))
        with pytest.raises(ValueError):
            audit.poses(tmp_path, model, proof, "train", "pinned", [3, 3])
