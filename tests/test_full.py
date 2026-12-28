"""Deterministic checks for the private Full-323K format, using synthetic G1 clips only."""

import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mimicplayground import data, full, g1

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import full_build as build
import full_pack as pack
import full_xmimic as adapter


def qpos(n):
    # Rz(2 t) Rx(0.7) gives a constant world angular velocity even with nonzero body roll.
    t = np.arange(n) / 30
    a, b = np.cos(0.35), np.sin(0.35)
    x = np.zeros((n, 36), np.float32)
    x[:, 0] = 3 * t
    x[:, 2] = 0.75
    x[:, 3:7] = np.column_stack((a * np.cos(t), b * np.cos(t), b * np.sin(t), a * np.sin(t)))
    x[::2, 3:7] *= -1  # same orientation, alternating quaternion hemisphere
    x[:, 7:] = t[:, None] * np.arange(1, 30) / 29
    return x


def test_exact_ticks_slerp_and_world_velocity():
    assert full.control_frames(70) == 116
    x = full.resample(qpos(70))
    assert (x.shape, x.dtype) == ((116, 76), np.float32)
    t = np.arange(116) / 50
    np.testing.assert_allclose(x[:, 0], 3 * t, atol=1e-6)
    np.testing.assert_allclose(x[:, 12:15], np.tile([3, 0, 0], (len(t), 1)), atol=2e-5)
    np.testing.assert_allclose(x[:, 15:18], np.tile([0, 0, 2], (len(t), 1)), atol=5e-6)
    np.testing.assert_allclose(x[:, 47:], np.tile(np.arange(1, 30) / 29, (len(t), 1)), atol=8e-6)
    rotations = x[:, 3:12].reshape(-1, 3, 3)
    np.testing.assert_allclose(np.linalg.det(rotations), 1, atol=2e-7)
    np.testing.assert_allclose(rotations[:, 1, 0], np.sin(2 * t), atol=1e-7)
    assert len(full.resample(qpos(2))) == 2
    fixed = np.repeat(qpos(1), 5, axis=0)
    fixed[1::2, 3:7] *= -1
    np.testing.assert_allclose(full.resample(fixed)[:, 15:18], 0, atol=1e-12)


def payload(row, interval=(0, 120), *, joints=None, fps=30, values=None, **info):
    meta = {
        "source_motion": row["source_motion"],
        "subset": row["subset"],
        "rel_path": row["motion"],
        "start_frame": interval[0],
        "end_frame": interval[1],
        "robot": "unitree_g1",
        "binding_sha256": full.BINDING_SHA,
        **info,
    }
    output = io.BytesIO()
    np.savez(
        output,
        qpos=qpos(row["frames"]) if values is None else values,
        fps=fps,
        joint_names=["floating_base_joint", *(g1.JOINTS if joints is None else joints)],
        s0_meta=json.dumps(meta),
    )
    return output.getvalue()


def example(name="clip"):
    path = f"motion_decode/ab/{name}.npz"
    return {
        "motion": path,
        "name": "motion_decode_" + full.digest(path),
        "frames": 70,
        "subset": "motion_decode",
        "source_motion": "walk.npz",
        "fps": 30,
        "format": "roto_npz",
    }


@pytest.mark.parametrize(
    "options",
    [
        {"joints": g1.JOINTS[::-1]},
        {"fps": 60},
        {"robot": "other"},
        {"binding_sha256": ""},
        {"source_motion": "wrong"},
        {"interval": (12, 10)},
        {"values": qpos(68)},
    ],
)
def test_reject_incompatible_retargeting(options):
    row = example()
    with pytest.raises(ValueError):
        full.convert(payload(row, **options), row)


def test_reject_bad_quaternions_and_nonfinite_values():
    x = qpos(5)
    x[0, 3:7] = 0
    with pytest.raises(ValueError, match="quaternion"):
        full.resample(x)
    x[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        full.resample(x)


def test_recording_guard_merges_chunk_names():
    a = example() | {"source_motion": "clean/walk__seg001_f000_010__seg002_f003_009.npz"}
    b = example() | {"source_motion": "walk.npz"}
    assert build.recording(a) == build.recording(b)
    style = {"source_motion": "100style/Dance_FR__0000_1000/motion.npz", "subset": "100style"}
    assert build.recording(style) == ("100style", "Dance_FR")


def test_block_resume_and_integrity(tmp_path):
    row = example()
    source = tmp_path / row["motion"]
    source.parent.mkdir(parents=True)
    source.write_bytes(payload(row))
    job = tmp_path, tmp_path, 0, [row]
    build.convert_block(job)
    states = tmp_path / "00000.npy"
    original = data.sha(states)
    mtime = states.stat().st_mtime_ns
    build.convert_block(job)
    assert states.stat().st_mtime_ns == mtime
    states.write_bytes(b"truncated")
    with pytest.raises(ValueError):
        build.append_states(io.BytesIO(), states, 116, original)
    build.convert_block(job)
    assert data.sha(states) == original
    (tmp_path / "00000.json").write_bytes(b"{")
    build.convert_block(job)
    assert json.loads((tmp_path / "00000.json").read_bytes())["digest"] == original
    target = io.BytesIO()
    build.append_states(target, states, 116, original)
    assert target.getvalue() == full.resample(qpos(70)).tobytes()


def test_compact_streaming_across_bin_and_clip_boundaries(tmp_path):
    lengths = [2, 50, 51, 52, 100, 101, 102]
    names = [str(i) for i in range(len(lengths))]
    clips = [{"name": k, "resampled_frames": n} for k, n in zip(names, lengths)]
    states = np.random.default_rng(21).normal(size=(sum(lengths), 76)).astype(np.float32)
    pack.write_compact(tmp_path, {"motions": clips, "states_sha256": "test"}, states, batch=17)
    meta = json.loads((tmp_path / "meta.json").read_bytes())
    assert meta["names"] == names and meta["num_frames"] == len(states)

    def load(key):
        return np.load(tmp_path / f"{key}.npy")

    np.testing.assert_array_equal(load("root_p"), states[:, :3])
    np.testing.assert_array_equal(load("rest_fp16"), states[:, 3:].astype(np.float16))
    np.testing.assert_array_equal(load("clip_id"), np.repeat(np.arange(len(clips)), lengths))
    clip_start, clip_end = load("clip_start"), load("clip_end")
    assert clip_start[0] == 0 and np.array_equal(clip_start[1:], clip_end[:-1] + 1)
    starts = [(i, f) for i, (a, b) in enumerate(zip(clip_start, clip_end)) for f in range(a, b, 50)]
    assert list(zip(load("bin_clip"), load("bin_start"))) == starts
    assert meta["num_bins"] == len(starts)
    frame_bin = load("frame_bin")
    np.testing.assert_array_equal(load("bin_clip")[frame_bin], load("clip_id"))
    np.testing.assert_array_equal(frame_bin[clip_end], frame_bin[clip_end - 1])


def test_compact_checksums_and_guard(tmp_path, monkeypatch):
    (tmp_path / "compact").mkdir()
    monkeypatch.setattr(full, "CLIPS", 1)
    monkeypatch.setattr(full, "FRAMES", 51)
    monkeypatch.setattr(full, "INTERVALS", 1)
    monkeypatch.setattr(full, "NAMES_SHA", full.digest("one"))
    pack.write_compact(
        tmp_path / "compact",
        {"motions": [{"name": "one", "resampled_frames": 51}], "states_sha256": full.STATES_SHA},
        np.zeros((51, 76), np.float32),
    )
    for name in full.COMPACT_FILES:
        if not (tmp_path / name).exists():
            (tmp_path / name).write_bytes(name.encode())
    checksums = {name: data.sha(tmp_path / name) for name in full.COMPACT_FILES}
    build.save_json(tmp_path / "compact.json", checksums)
    monkeypatch.setattr(full, "COMPACT_SHA", data.sha(tmp_path / "compact.json"))
    full.verify_compact(tmp_path)
    (tmp_path / "compact/frame_bin.npy").write_bytes(b"other store")
    with pytest.raises(ValueError, match="frame_bin"):
        full.verify_compact(tmp_path)
    cfg = SimpleNamespace(bones_store=tmp_path, bones_clip_list="", bones_limit=1)
    with pytest.raises(ValueError, match="complete"):
        adapter.check_training_store(cfg, None)


def test_synthetic_build_isolated_prefix_and_duplicate_content(tmp_path, monkeypatch):
    import hashlib

    raw, prefix, store = (tmp_path / key for key in ("raw", "base", "out"))
    (raw / "motion_decode/ab").mkdir(parents=True)
    (prefix / "curricula").mkdir(parents=True)
    work = store / ".blocks"
    work.mkdir(parents=True)
    names = ["before"]
    prefix_rows = np.arange(2 * 76, dtype=np.float32).reshape(2, 76)
    np.save(prefix / "states.npy", prefix_rows)
    prefix_clips = [
        {
            "name": names[0],
            "filename": "g1/csv/date/before.csv",
            "source_frames": 4,
            "resampled_frames": 2,
            "start": 0,
            "end_inclusive": 1,
        }
    ]
    build.save_json(prefix / "library.json", {"motions": prefix_clips})
    build.save_json(
        prefix / full.TAXONOMY,
        {
            "groups": [{"id": 0}],
            "families": [{"id": 0}],
            "clip_group_ids": [0],
            "clip_family_ids": [0],
        },
    )
    rows = [example("a"), example("b")]
    held = example("held") | {"source_motion": "unused.npz"}
    for i, row in enumerate([*rows, held]):
        (raw / row["motion"]).write_bytes(payload(row, (i * 120, (i + 1) * 120)))
    build.save_json(raw / "train_manifest_s2_v6_super_plus.json", {"clips": rows[::-1]})
    build.save_json(raw / "heldout_manifest_full.json", {"clips": [held]})
    for key, value in {
        "PREFIX_ROWS_SHA": hashlib.sha256(prefix_rows).hexdigest(),
        "PREFIX_RECORDS_SHA": full.records_sha(prefix_clips),
        "PREFIX_STATES_SHA": data.sha(prefix / "states.npy"),
        "PREFIX_GROUPS_SHA": data.sha(prefix / full.TAXONOMY),
        "PREFIX_SHA": data.sha(prefix / "library.json"),
        "TRAIN_SHA": data.sha(raw / "train_manifest_s2_v6_super_plus.json"),
        "HOLDOUT_SHA": data.sha(raw / "heldout_manifest_full.json"),
        "HELD_QPOS_SHA": full.digest(hashlib.sha256(qpos(70)).hexdigest()),
        "SUBSETS": {"motion_decode": (2, 232, full.names_sha(rows))},
        "NAMES_SHA": full.names_sha(prefix_clips + rows),
        "CLIPS": 3,
        "FRAMES": 234,
        "INTERVALS": 7,
    }.items():
        monkeypatch.setattr(full, key, value)
    monkeypatch.setattr(data, "CLIPS", 1)
    monkeypatch.setattr(data, "FRAMES", 2)
    monkeypatch.setattr(data, "NAMES_SHA", full.names_sha(prefix_clips))
    base, ordered, audit = build.inputs(raw, prefix)
    assert ordered == rows
    build.convert_block((raw, work, 0, ordered))
    with pytest.raises(ValueError, match="library.pending"):
        build.assemble(store, work, prefix, base, ordered, audit, raw)
    assert not (store / "library.json").exists()
    assert audit["extra_repeated_qpos"] == 1
    assert audit["extra_heldout_content_matches"] == 1
    assert audit["extra_heldout_unseen_unique_qpos"] == 0
    assert audit["excluded_heldout_path_sha256"] == [full.digest(held["motion"])]
    for key, name in (
        ("LIBRARY_SHA", "library.pending"),
        ("INDEX_SHA", "index.json"),
        ("SELECTION_SHA", "selection.json"),
        ("TAXONOMY_SHA", full.TAXONOMY),
        ("STATES_SHA", "states.npy"),
    ):
        monkeypatch.setattr(full, key, data.sha(store / name))
    build.assemble(store, work, prefix, base, ordered, audit, raw)
    groups = json.loads((store / full.TAXONOMY).read_bytes())
    assert groups["clip_group_ids"] == [0, 1, 1] and groups["clip_family_ids"] == [0, 1, 1]
    meta, states = data.library(store)
    assert meta["motions"][:1] == prefix_clips
    np.testing.assert_array_equal(states[:2], prefix_rows)
    np.testing.assert_array_equal(states[2:118], full.resample(qpos(70)))
    clips = meta["motions"]
    clips[-1]["source_interval"] = clips[-2]["source_interval"]
    with pytest.raises(ValueError, match="Duplicate source"):
        full.check_clips(clips)
    clips[-1]["start"] -= 1
    with pytest.raises(ValueError, match="boundary"):
        full.check_clips(clips)
    clips[0]["filename"] = "changed"
    with pytest.raises(ValueError, match="prefix"):
        full.check_clips(clips)
    with (store / "states.npy").open("r+b") as f:
        f.seek(states.offset)
        f.write(b"x")
    with pytest.raises(ValueError, match="checksum"):
        full.library(store)
    (store / "evaluation.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="fixture"):
        full.library(store, verify=False)
    (store / "index.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="index"):
        full.library(store, verify=False)


def test_fixture_schema_and_hash(tmp_path, monkeypatch):
    fixture = tmp_path / "evaluation.npz"
    monkeypatch.setattr(full, "CLIPS", 4096)
    for ids in (np.arange(4096), np.repeat(0, 4096)):
        np.savez(
            fixture,
            initial=np.zeros((4096, 29), np.float32),
            ids=ids,
            states=full.STATES_SHA,
            changed=np.array([], dtype=int),
        )
        monkeypatch.setattr(full, "FIXTURE_SHA", data.sha(fixture))
        if ids[1]:
            full.verify_fixture(fixture)
        else:
            with pytest.raises(ValueError, match="schema"):
                full.verify_fixture(fixture)


def test_loaded_motion_guard_and_table_capacity(tmp_path, monkeypatch):
    (tmp_path / "compact").mkdir()
    np.save(tmp_path / "compact/moments.npy", np.zeros((9, 4), np.int32))
    np.save(tmp_path / "compact/postures.npy", np.zeros((10, 4), np.int32))
    for name, pin in (("selection.json", "SELECTION_SHA"), ("compact.json", "COMPACT_SHA")):
        (tmp_path / name).write_text(name)
        monkeypatch.setattr(full, pin, data.sha(tmp_path / name))
    practice = SimpleNamespace(MOMENTS=3, FIRST=4)
    real = SimpleNamespace(ROOM=1)
    monkeypatch.setitem(sys.modules, "xmimic", SimpleNamespace(practice=practice, real_pass=real))
    cfg = SimpleNamespace(bones_store=tmp_path, bones_limit=0, bones_clip_list="", num_envs=2)
    names = ["a", "b", "c", "d"]
    monkeypatch.setattr(full, "CLIPS", 4)
    monkeypatch.setattr(full, "NAMES_SHA", full.digest("\n".join(names)))
    motion = SimpleNamespace(
        is_compact=True,
        names=names,
        num_bins=full.INTERVALS,
        num_frames=full.FRAMES,
        library_sha256=full.STATES_SHA,
        num_joints=29,
    )
    adapter.check_training_store(cfg, motion)
    assert practice.MOMENTS >= 10 and real.ROOM * cfg.num_envs >= len(names)
    motion.names = names[::-1]
    with pytest.raises(ValueError, match="different"):
        adapter.check_training_store(cfg, motion)
