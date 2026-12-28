"""Small, non-private checks for source order, identical references and diagnostic weights."""

import hashlib
import json

import numpy as np
import pytest

from mimicplayground import catalog, data, full, full_breakdown
from mimicplayground import full_heldout as held


def test_key_digest_and_scope_isolation():
    keys = [("motion_decode", "样本", 1000, 1500), ("100style", "b", 0, 1000)]
    canonical = '["100style","b",0,1000]\n["motion_decode","样本",1000,1500]'
    assert held.selection_sha(keys) == hashlib.sha256(canonical.encode()).hexdigest()
    assert held.selection_sha(keys[::-1]) == held.selection_sha(keys)
    with pytest.raises(ValueError, match="scope or protocol"):
        catalog.for_evidence(held.SCOPE, held.PROTOCOL)


def test_heldout_order_bounds_and_identity(tmp_path, monkeypatch):
    keys = [("motion_decode", s, 0, 4) for s in ("a", "b", "c")]
    for name, value in {
        "SELECTION_SHA": held.selection_sha(keys),
        "CLIPS": 3,
        "UNIQUE": 2,
        "FRAMES": 6,
    }.items():
        monkeypatch.setattr(held, name, value)
    rows = []
    for i, key in enumerate(keys):
        rows.append(
            {
                "source_key": key,
                "source_sha256": full.digest(key[1]),
                "subset": key[0],
                "source_interval": [0, 4],
                "qpos_sha256": str(i % 2),
                "start": 2 * i,
                "end_inclusive": 2 * i + 1,
                "source_frames": 2,
                "resampled_frames": 2,
            }
        )
    monkeypatch.setattr(full, "HELD_QPOS_SHA", full.digest("0\n0\n1"))
    states = np.zeros((6, 76), np.float32)
    states[2:4] = 1
    ids, copies = held.validate(rows, states)
    assert ids.tolist() == [0, 1]
    assert copies == [
        {"id": 2, "same_as": 0, "frames_inclusive": [4, 5], "original_frames_inclusive": [0, 1]}
    ]
    with pytest.raises(ValueError, match="order"):
        held.validate(rows[::-1], states)
    bad = states.copy()
    bad[4, 0] = 1
    with pytest.raises(ValueError, match="different control"):
        held.validate(rows, bad)
    np.save(tmp_path / "states.npy", states)
    monkeypatch.setattr(held, "STATES_SHA", data.sha(tmp_path / "states.npy"))
    meta = {
        "states_sha256": held.STATES_SHA,
        "revision": held.REVISION,
        "selection_sha256": held.SELECTION_SHA,
        "training_index_sha256": full.INDEX_SHA,
        "motions": rows,
        "duplicates": copies,
    }
    (tmp_path / "library.json").write_text(json.dumps(meta))
    monkeypatch.setattr(held, "LIBRARY_SHA", data.sha(tmp_path / "library.json"))
    np.savez(
        tmp_path / "evaluation.npz",
        states=held.STATES_SHA,
        unique_ids=ids,
        initial=np.zeros((3, 29), np.float32),
    )
    monkeypatch.setattr(held, "FIXTURE_SHA", data.sha(tmp_path / "evaluation.npz"))
    all_rows, bounds = held.selection(tmp_path)
    unique, unique_bounds = held.selection(tmp_path, True)
    assert len(bounds) == 3 and len(unique_bounds) == 2
    assert unique["ids_sha256"] != all_rows["ids_sha256"]
    assert bounds[2][:3] == (2, 4, 6)
    (tmp_path / "evaluation.npz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="evaluation.npz"):
        held.library(tmp_path)


@pytest.mark.parametrize("block", [1, 3, 8, 64])
def test_joint_window_search_is_exact_across_blocks_but_stops_at_clip_boundaries(block):
    train = np.zeros((16, 76), np.float32)
    train[:, 46] = np.arange(len(train))
    train[:, :3] = 4
    train[:, 47:] = 1
    probe = np.concatenate((train[2:7], train[6:11], train[11:16], train[2:7], train[2:7]))
    probe[:, :3] = -8
    probe[:, 47:] = 2
    probe[:, 18:20] = -0.0
    probe[-1, 46] += 1
    clips = [{"start": i, "end_inclusive": i + 4, "resampled_frames": 5} for i in range(0, len(probe), 5)]
    matches = list(held.joint_windows(train, np.array([8, 16]), probe, clips, block=block))
    assert matches == [(0, 0, 2), (3, 0, 2), (2, 1, 11)]


def test_joint_window_search_matches_brute_force_for_mixed_lengths():
    rng = np.random.default_rng(23)
    train = rng.normal(size=(100, 76)).astype(np.float32)
    ends = np.array([30, 61, 100])
    windows = [(0, 4), (26, 30), (30, 37), (59, 65), (92, 100), (15, 21)]
    probe = np.concatenate([train[a:b] for a, b in windows])
    probe[-1, 45] += 1
    clips, expected, cursor = [], [], 0
    for i, (first, last) in enumerate(windows):
        n = last - first
        clips.append({"start": cursor, "end_inclusive": cursor + n - 1, "resampled_frames": n})
        for j, (start, end) in enumerate(zip([0, *ends[:-1]], ends)):
            for k in range(start, end - n + 1):
                if np.array_equal(train[k : k + n, 18:47], probe[cursor : cursor + n, 18:47]):
                    expected.append((i, j, k))
        cursor += n
    assert sorted(held.joint_windows(train, ends, probe, clips, block=7)) == sorted(expected)


def test_overlap_counts_occurrences_and_distinct_heldout_ids(monkeypatch):
    train = np.zeros((8, 76), np.float32)
    rows = [{"end_inclusive": 3}, {"end_inclusive": 7, "subset": "100style"}]
    probe = train[:2]
    clips = [{"start": 0, "resampled_frames": 2, "end_inclusive": 1}]
    monkeypatch.setattr(full, "library", lambda path: ({"motions": rows}, train))
    monkeypatch.setattr(held, "library", lambda path: ({"motions": clips}, probe, None, None))
    report = held.audit(None, None)
    assert report["heldout_clips_matched"] == 1
    assert report["exact_joint_windows"] == {"bones_seed": 3, "motion_decode": 0, "100style": 3}


def measurements(failed, error):
    return {
        "failed": failed,
        "steps": 2,
        "progress": 1.0,
        "mpjpe_mm": error,
        "root_xy_cm": error / 2,
        "joint_mae_deg": 1.0,
        "saturation": 0.0,
        "contact_pairs": 0,
        "foot_slide_cm_s": None,
    }


def test_diagnostic_means_do_not_count_duplicates_twice():
    clips = [
        {},
        {"subset": "motion_decode", "source_sha256": "a", "qpos_sha256": "x"},
        {"subset": "motion_decode", "source_sha256": "b", "qpos_sha256": "x"},
        {"subset": "motion_decode", "source_sha256": "b", "qpos_sha256": "y"},
    ]
    rows = {i: {"nominal": measurements(i == 1, error)} for i, error in enumerate([10, 20, 30, 40])}
    result = full_breakdown.summarize(clips, rows, "nominal")
    assert result["by_subset"]["motion_decode"]["success"] == pytest.approx(2 / 3)
    assert result["observed_subset_macro"]["success"] == pytest.approx((1 + 2 / 3) / 2)
    assert result["extension_source_macro"]["mpjpe_mm"] == pytest.approx((20 + (30 + 40) / 2) / 2)
    assert result["extension_qpos_macro"]["mpjpe_mm"] == pytest.approx(((20 + 30) / 2 + 40) / 2)
    assert result["extension_qpos_macro"]["groups"] == 2


def test_heldout_evidence_rejects_missing_or_altered_rows(tmp_path):
    m = measurements(False, 12.0)
    summary = {"profiles": {"nominal": full_breakdown.aggregate([m])}, "count": 1}
    row = {"id": 1, "nominal": m}
    (tmp_path / "clips.jsonl").write_text(json.dumps(row) + "\n")
    assert full_breakdown.heldout_rows(tmp_path, summary, [1])[1]["nominal"]["steps"] == 2
    with pytest.raises(ValueError, match="Incomplete"):
        full_breakdown.heldout_rows(tmp_path, summary, [1, 2])
    summary["profiles"]["nominal"]["failed"] = 1
    with pytest.raises(ValueError, match="aggregate"):
        full_breakdown.heldout_rows(tmp_path, summary, [1])
    m["contact_pairs"] = 1
    (tmp_path / "clips.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="measurements"):
        full_breakdown.heldout_rows(tmp_path, summary, [1])


def test_heldout_pair_uses_common_success_and_distinct_keys(monkeypatch):
    motions = [
        {"subset": "motion_decode", "source_sha256": "x", "qpos_sha256": "a"},
        {"subset": "motion_decode", "source_sha256": "y", "qpos_sha256": "a"},
        {"subset": "motion_decode", "source_sha256": "y", "qpos_sha256": "b"},
        {"subset": "100style", "source_sha256": "z", "qpos_sha256": "c"},
        {"subset": "100style", "source_sha256": "z", "qpos_sha256": "d"},
    ]
    a = {i: {"nominal": measurements(i == 3, e)} for i, e in enumerate((3, 6, 9, 1000, 2000))}
    b = {i: {"nominal": measurements(i == 4, e)} for i, e in enumerate((1, 3, 5, 2000, 1000))}
    identity = {k: "same" for k in full_breakdown.compare.IDENTITY}
    lhs = identity | {
        "protocol": held.PROTOCOL,
        "scope": held.SCOPE,
        "count": 5,
        "split": "all296",
        "ids_sha256": "ids",
        "selection_sha256": held.SELECTION_SHA,
        "policy_sha256": "before",
        "profiles": {"nominal": {}},
    }
    rhs = lhs | {"policy_sha256": "after"}
    monkeypatch.setattr(
        full_breakdown,
        "evidence",
        lambda store, path: (lhs, motions, a) if path == "before" else (rhs, motions, b),
    )
    result = full_breakdown.paired_heldout(None, "before", "after")
    p = result["profiles"]["nominal"]
    assert result["diagnostic_only"] and result["baseline_sha256"] == "before"
    assert p["common_success"] == 3 and p["common_failed"] == 0
    assert p["recovered"] == p["lost"] == 1
    assert p["paired"]["baseline"]["mpjpe_mm"] == 6
    assert p["paired"]["candidate"]["mpjpe_mm"] == 3
    assert p["paired_qpos_macro"]["baseline"]["mpjpe_mm"] == 6.75
    assert p["paired_source_macro"]["baseline"]["mpjpe_mm"] == 5.25
    assert p["by_subset"]["100style"]["paired"] == {}
    for field in ("xml_sha256", "ort", "ids_sha256", "split", "protocol"):
        rhs[field] = "different"
        with pytest.raises(ValueError, match="identical"):
            full_breakdown.paired_heldout(None, "before", "after")
        rhs[field] = lhs[field]
