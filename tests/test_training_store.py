"""Integration checks using the pinned training packages in the separate Torch environment."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from mimicplayground import train
from mimicplayground.catalog import FULL

ROOT = Path(__file__).resolve().parents[1]
MN = ROOT / "external/MimicNow"
PM = ROOT / "external/PartyMimic/src"


@pytest.fixture()
def store(tmp_path):
    rows = []
    start = 0
    for i, n in enumerate((2, 50, 51, 52, 100, 101, 177)):
        rows.append(
            {"name": f"synth-{i}", "resampled_frames": n, "start": start, "end_inclusive": start + n - 1}
        )
        start += n
    frames = np.random.default_rng(7).uniform(-1, 1, (start, 76)).astype(np.float32)
    frames[:, 3:12] = np.eye(3, dtype=np.float32).ravel()
    np.save(tmp_path / "states.npy", frames)
    (tmp_path / "library.json").write_text(json.dumps({"motions": rows, "num_frames": len(frames)}))
    return tmp_path


@pytest.mark.skipif(not MN.exists(), reason="fetch pinned MimicNow")
def test_mimicnow_full_uses_separate_entrypoint(tmp_path):
    args = ("mimicnow", MN, "python", tmp_path, tmp_path, 1, False)
    assert train.command(*args)[1] == "scripts/train.py"
    assert Path(train.command(*args, dataset=FULL)[1]).name == "mimicnow_stream.py"


@pytest.mark.skipif(
    not MN.exists() or not importlib.util.find_spec("torch"), reason="use the Torch environment"
)
def test_chunked_training_matches_native_compact_state_and_bins(store, monkeypatch):
    import torch

    monkeypatch.syspath_prepend(str(MN))
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    from mimicnow.compact_motion import CompactMotionLib
    from mimicnow_stream import init_streamed

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (80 << 30, 80 << 30))
    old = CompactMotionLib(store, None, "cpu")
    new = CompactMotionLib.__new__(CompactMotionLib)
    init_streamed(new, store, None, "cpu", chunk=31)
    assert new.names == old.names and new.states is None
    for key in ("clip_start", "clip_end", "clip_id", "clip_len", "frame_bin", "bin_clip", "bin_start"):
        original = getattr(old, key)
        result = getattr(new, key)
        assert result.dtype == original.dtype and torch.equal(result, original), key
    frames = torch.arange(old.num_frames)
    for before, after in zip(old.ref_state(frames), new.ref_state(frames), strict=True):
        assert torch.equal(before, after)
    assert torch.equal(old.goal(frames, 10), new.goal(frames, 10))


def test_party_only_enables_compact_velocity_in_full(tmp_path):
    args = ("partymimic", PM.parent, "python", tmp_path, tmp_path, 1, False)
    assert "--compact-qd" not in train.command(*args)
    assert "--compact-qd" in train.command(*args, dataset=FULL)


@pytest.mark.skipif(
    not PM.exists() or not importlib.util.find_spec("torch") or not importlib.util.find_spec("mjlab"),
    reason="use the Torch environment",
)
def test_party_keeps_fp32_pose_and_only_rounds_joint_velocities(store, monkeypatch):
    from types import SimpleNamespace

    import torch

    from mimicplayground.g1 import JOINTS

    monkeypatch.syspath_prepend(str(PM))
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    from party_train import from_store

    source = SimpleNamespace(joint_names=JOINTS)
    frames = np.load(store / "states.npy")
    packed = from_store(store, source, None, "cpu", compact=True)
    ix = torch.arange(len(frames))
    ref = packed.ref_state(ix)
    for a in ref:
        assert a.dtype == torch.float32
    assert torch.equal(torch.cat([a.flatten(1) for a in ref[:-1]], dim=-1), torch.from_numpy(frames[:, :47]))
    assert torch.equal(ref[-1], torch.from_numpy(frames[:, 47:]).half().float())
    frames[:, 47:] = frames[:, 47:].astype(np.float16)
    np.save(store / "states.npy", frames)
    exact = from_store(store, source, None, "cpu")
    for motion in (packed, exact):
        motion.set_interface("joint", (), "none")
    assert torch.equal(packed.goal(ix, 10), exact.goal(ix, 10))
    assert torch.equal(packed.bin_features(), exact.bin_features())
