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


@pytest.mark.parametrize("recipe", ["official", "budget30", "study"])
def test_party_full_keeps_fp32_by_default(tmp_path, recipe):
    opts = {"duration": 3600} if recipe == "study" else {}
    args = ("partymimic", PM.parent, "python", tmp_path, tmp_path, 1, False, recipe)
    full = train.command(*args, dataset=FULL, **opts)
    assert "--stream-fp32" in full and "--compact-qd" not in full
    bones = train.command(*args, **opts)
    assert "--compact-qd" not in bones and "--stream-fp32" not in bones


def test_party_streaming_and_velocity_precision_are_independent_studies(tmp_path):
    args = ("partymimic", PM.parent, "python", tmp_path, tmp_path, 1, False)
    bones = train.command(*args)
    assert "--compact-qd" not in bones and "--stream-fp32" not in bones
    full = train.command(*args, "study", dataset=FULL, layout="stream-fp32", duration=300)
    assert "--stream-fp32" in full and "--compact-qd" not in full
    study = train.command(*args, "study", dataset=FULL, layout="compact-qd", duration=300)
    assert "--compact-qd" in study and "--stream-fp32" not in study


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
    from party_train import LocalVector, from_store

    source = SimpleNamespace(joint_names=JOINTS)
    frames = np.load(store / "states.npy")
    packed = from_store(store, source, None, "cpu", compact=True)
    assert isinstance(packed.root_w_local, LocalVector)
    assert isinstance(packed.root_v_local, LocalVector)
    assert packed.clip_id.dtype == torch.int32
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


@pytest.mark.skipif(
    not PM.exists() or not importlib.util.find_spec("torch") or not importlib.util.find_spec("mjlab"),
    reason="use the Torch environment",
)
def test_party_streamed_fp32_matches_full_states_goals_and_contact(store, monkeypatch):
    from types import SimpleNamespace

    import torch

    from mimicplayground.g1 import JOINTS

    monkeypatch.syspath_prepend(str(PM))
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    from party_train import from_store

    class Kin:
        def forward(self, position, rotation, velocity, omega, joint, qd):
            positions = torch.stack((position, position + joint[..., :3]), dim=1)
            velocities = torch.stack((velocity, velocity + qd[..., :3]), dim=1)
            return positions, None, velocities, None

    source = SimpleNamespace(joint_names=JOINTS)
    full = from_store(store, source, Kin(), "cpu")
    streamed = from_store(store, source, Kin(), "cpu", stream=True)
    ix = torch.arange(full.num_frames)
    for motion in (full, streamed):
        motion.set_interface("joint", (), "none")
        motion.set_ref_contact([0, 1], margin=0.42, vmax=0.9)
    assert 0 < full.ref_contact.sum() < full.ref_contact.numel()
    assert torch.equal(full.ref_contact, streamed.ref_contact[ix])
    for a, b in zip(full.ref_state(ix), streamed.ref_state(ix), strict=True):
        assert a.dtype == b.dtype == torch.float32
        assert torch.equal(a, b)
    for name in ("frame_bin", "clip_id", "bin_clip", "bin_start", "clip_end"):
        assert torch.equal(getattr(full, name), getattr(streamed, name))
    assert torch.equal(full.bin_features(), streamed.bin_features())
    assert torch.equal(full.goal(ix, 10), streamed.goal(ix, 10))
    assert torch.equal(full.bodies(ix[:, None])[0], streamed.bodies(ix[:, None])[0])
    packed = from_store(store, source, Kin(), "cpu", compact=True)
    rounded = np.load(store / "states.npy")
    rounded[:, 47:] = rounded[:, 47:].astype(np.float16)
    np.save(store / "states.npy", rounded)
    expected = from_store(store, source, Kin(), "cpu")
    for lib in (expected, packed):
        lib.set_ref_contact([0, 1], margin=0.42, vmax=0.9)
    assert type(packed.ref_contact) is type(streamed.ref_contact)
    assert packed.ref_contact.values.dtype == torch.bool
    assert torch.equal(expected.ref_contact, packed.ref_contact[ix])
    with pytest.raises(ValueError):
        from_store(store, source, Kin(), "cpu", stream=True, compact=True)


@pytest.mark.skipif(not importlib.util.find_spec("torch"), reason="use the Torch environment")
def test_contact_quantiles_use_the_original_linear_interpolation(monkeypatch):
    import torch

    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    from party_train import per_clip_floor

    g = torch.Generator().manual_seed(24)
    lengths = [2, 202, 151, 1667, 1025, 16, 30, 77, 300, 80, 22, 9999]
    z = torch.randn(sum(lengths), 2, generator=g)
    for q in (0.05, 0.0, 0.5, 1.0):
        expected = torch.cat([v.quantile(q, dim=0).expand_as(v) for v in z.split(lengths)])
        actual = per_clip_floor(z, lengths, q)
        assert torch.equal(expected, actual)


@pytest.mark.skipif(
    not MN.exists() or not importlib.util.find_spec("torch"), reason="use the Torch environment"
)
def test_streamed_mimicnow_curriculum_matches_native_without_full_conversions(store, monkeypatch):
    import torch

    monkeypatch.syspath_prepend(str(MN))
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    # Isolate the pure Torch clustering function from Isaac Lab's simulator imports.
    import sys
    from types import SimpleNamespace

    from mimicnow.compact_motion import CompactMotionLib, HalfField

    monkeypatch.setitem(sys.modules, "mimicnow.mdp", SimpleNamespace(MAX_STEP_REWARD=1))
    from mimicnow.failure_segment_reset import reference_rarity
    from mimicnow_stream import init_streamed, streamed_rarity

    motion = CompactMotionLib.__new__(CompactMotionLib)
    init_streamed(motion, store, None, "cpu", chunk=31)
    args = {"clusters": 4, "iters": 5, "seed": 3, "chunk": 3, "return_labels": True}
    ref = reference_rarity(motion, **args)

    def full(_):
        raise AssertionError("Attempted full conversion")

    monkeypatch.setattr(HalfField, "_full", full)
    initial = torch.get_rng_state()
    for block in (12, 50, 121, motion.num_frames):
        actual = streamed_rarity(motion, **args, frames_per_block=block)
        assert torch.equal(actual[0], ref[0]) and torch.equal(actual[1], ref[1])
    assert torch.equal(initial, torch.get_rng_state())
