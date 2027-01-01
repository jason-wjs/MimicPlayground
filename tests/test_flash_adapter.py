"""Integration checks with the pinned FlashMimic source and its optional environment."""

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from mimicplayground import data, g1, sim
from mimicplayground.g1 import Q0, SCALE, goal

upstream = Path(__file__).resolve().parents[1] / "external/FlashMimic"
if not upstream.is_dir():
    pytest.skip("requires external/FlashMimic", allow_module_level=True)
torch = pytest.importorskip("torch")
pytest.importorskip("unilab")
sys.path.insert(0, str(upstream / "deploy"))
import flashmimic_contract as contract

from tools import flash_adapter as flash


@pytest.mark.parametrize("scale", [contract.SONIC_ACTION_SCALE_SDK, SCALE])
def test_actor_observation_matches_upstream(scale):
    # SDK channels have distinct values, including hip pitch and a nonzero action history.
    rng = np.random.default_rng(18)
    x = rng.normal(size=(11, 76)).astype("f")
    quat = rng.normal(size=(11, 4)).astype("f")
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    for row, q in zip(x, quat, strict=True):
        matrix = np.empty(9)
        mujoco.mju_quat2Mat(matrix, q.astype(float))
        row[3:12] = matrix
    order = contract.POLICY_TO_JOINT_ARR
    ref = contract.compute_supermimic_goal_at_frame(
        0, x[:, :3], quat, x[:, 12:15], x[:, 15:18], x[:, 18:47][:, order], x[:, 47:][:, order]
    )
    h = rng.normal(size=(10, 99)).astype("f")
    builder = contract.FlashMimicObsBuilder(enable_yaw_alignment=False)
    for row in h:
        row[61:64] = [0, 0, -1]
        row[93:] = contract.quat_to_rot6(quat[0])
        expected = builder.update(
            pelvis_quat_wxyz=[1, 0, 0, 0],
            pelvis_ang_vel_b=row[58:61],
            joint_pos_sdk=Q0 + row[:29],
            joint_vel_sdk=row[29:58],
            last_physical_action_policy=(row[64:93] * SCALE / scale)[order],
            ref_root_quat_wxyz=quat[0],
            ref_joint_pos_policy=x[0, 18:47][order],
            goal_vec=ref,
        )
    pose = np.r_[np.eye(3).ravel(), x[0, 3:12], x[0, 18:47]].astype("f")
    inputs = [torch.from_numpy(a) for a in (h[None], goal(x), pose[None])]
    actual = flash.Controller(None, scale).observation(*inputs)
    np.testing.assert_allclose(actual[0].numpy(), expected, atol=3e-6)


def test_sparse_native_lookahead_is_not_silently_relabelled():
    from flashmimic.config import load_config

    cfg = load_config(upstream / "configs/g1_default.yaml")
    with pytest.raises(ValueError, match="lookahead"):
        flash.check_config(cfg)


def test_smoke_checkpoint_to_dynamic_policy(tmp_path):
    from export_onnx import DeterministicPolicyWithDecoderExportModule, load_actor_and_config

    store = tmp_path / "data"
    data.smoke_store(store)
    ckpt = tmp_path / "smoke.pt"
    flash.smoke(store, ckpt, 3)
    pack = torch.load(ckpt, weights_only=True)
    assert pack["method"] == "ema" and pack["update_count"] == 1
    actor, norm, doc, _ = load_actor_and_config(ckpt, None)
    assert contract.extract_future_frame_offsets(doc) == list(range(1, 11))
    decoder = DeterministicPolicyWithDecoderExportModule(
        actor, norm, contract.ActionDecoderConfig.from_run_config(doc)
    ).eval()
    path = tmp_path / "policy.onnx"
    flash.export(ckpt, path)
    policy = sim.Policy(path)
    with np.load(path.with_suffix(".check.npz")) as fixture:
        args = {k: fixture[k] for k in ("history", "goal", "pose")}
    with torch.no_grad():
        obs = flash.Controller(None).observation(**{k: torch.from_numpy(v) for k, v in args.items()})
        expected = decoder(obs)[3].numpy()
    np.testing.assert_allclose(Q0 + SCALE * policy.run(args), expected, atol=1e-4, rtol=1e-5)


def test_packed_motion_and_clock(tmp_path):
    from flashmimic.engine.runner import TrainingRunner

    data.smoke_store(tmp_path / "store")
    store = tmp_path / "store"
    states = np.load(store / "states.npy")
    states[:, 12:18] = np.arange(6)
    states[:, 47:] = np.arange(29)
    np.save(store / "states.npy", states)
    flash.prepare(store, smoke=True)
    assets = flash.assets(store, smoke=True)
    cfg = flash.resolve(3)
    runner = TrainingRunner(cfg, assets=assets)
    assert cfg.seed == 3 and cfg.motion_table_storage == "cuda"
    assert cfg.raw_config["algo"]["algo_params"]["compact_replay"] is True
    assert cfg.raw_config["algo"]["replay_buffer_n"] == 384
    assert runner.scheduler.progress_from_clocks(pure_train_elapsed_s=900, critic_updates=1) == 0.5
    assert cfg.raw_config["env"]["commands"]["motion"]["params"]["future_frame_offsets"] == list(range(1, 11))
    np.testing.assert_array_equal(assets.motion_ends, [101, 202, 303, 404])
    rows = assets.motion_ref.numpy()
    assert rows.shape == (404, 240)
    np.testing.assert_array_equal(rows[:, 7:13], states[:, 12:18])
    np.testing.assert_array_equal(rows[:, -58:], states[:, 18:])
    assert np.allclose(rows[0, 3:7], [1, 0, 0, 0])
    states[0, 0] = 99
    np.save(store / "states.npy", states)
    with pytest.raises(ValueError, match="cache"):
        flash.assets(store, smoke=True)


def test_sprint_preserves_per_transition_reuse_and_dr():
    cfg = flash.resolve(0, "flashmimic-sprint")
    raw = cfg.raw_config
    assert cfg.num_envs == 6144 and cfg.learning_starts == 98
    assert cfg.updates_per_env_step * cfg.batch_size / cfg.num_envs == 2
    assert cfg.batch_size == 4096 and cfg.replay_buffer_n == 384
    assert cfg.schedule_config.wall_clock_schedules
    assert cfg.schedule_config.horizon_seconds == 1800
    actor = raw["algo"]["algo_params"]["actor_config"]["kwargs"]
    assert actor["equivariant_mode"] == "paired_1x"
    assert raw["algo"]["algo_params"]["compact_replay"] is True
    for key in ("friction_stratified", "wrist_load_dr"):
        assert raw["flashmimic"][key] == flash.aligned_config()["flashmimic"][key]
    flash.check_config(raw)
    with pytest.raises(ValueError, match="method"):
        flash.resolve(3, "other")


def test_hip_pitch_changes_only_the_two_drives(tmp_path):
    from flashmimic.assets.scene import materialize_scene
    from flashmimic.engine.sim import model
    from flashmimic.robots import G1

    before = flash.aligned_config("flashmimic-sprint")
    after = flash.aligned_config("flashmimic-sprint-88")
    original = before["env"]["actions"].pop("joint_pos")
    adjusted = after["env"]["actions"].pop("joint_pos")
    assert before == after
    meshes = upstream.parent / "MimicNow/data/g1_description/meshes"
    if not meshes.is_dir():
        pytest.skip("requires the G1 mesh assets")
    xml = materialize_scene(tmp_path, mesh_dir=meshes)
    _, old = model(xml, original, spec=G1)
    _, new = model(xml, adjusted, spec=G1)
    np.testing.assert_array_equal(old[3, [0, 6]], [139, 139])
    assert np.array_equal(np.flatnonzero((new != old).any(axis=0)), [0, 6])
    for candidate, target in zip(
        new, (g1.KP, g1.KD, -g1.LIMIT, g1.LIMIT, g1.ARMATURE, g1.SCALE, g1.Q0), strict=True
    ):
        np.testing.assert_allclose(candidate[[0, 6]], target[[0, 6]], atol=1e-4)
    cfg = flash.resolve(0, "flashmimic-sprint-88")
    assert cfg.raw_config["env"]["actions"]["joint_pos"] == adjusted


def test_decoded_joint_targets_follow_the_matched_profile(tmp_path):
    from flashmimic.algorithms.checkpoint import load_actor_checkpoint

    store = tmp_path / "data"
    data.smoke_store(store)
    checkpoint = tmp_path / "actor.pt"
    flash.smoke(store, checkpoint, 7, "flashmimic-sprint-88")
    path = tmp_path / "policy.onnx"
    flash.export(checkpoint, path)
    saved = load_actor_checkpoint(checkpoint)
    decoder = contract.FlashMimicActionDecoder(
        contract.ActionDecoderConfig.from_run_config(saved.config),
        action_scale_policy=g1.SCALE[contract.POLICY_TO_JOINT_ARR],
    )
    model = sim.Policy(path)
    with np.load(path.with_suffix(".check.npz")) as record:
        inp = {k: record[k] for k in ("history", "goal", "pose")}
    obs = flash.Controller(None, g1.SCALE).observation(**{k: torch.from_numpy(v) for k, v in inp.items()})
    action = saved.deterministic_action(obs).numpy()
    expected = np.stack(
        [decoder.decode(a, obs_1749=x).joint_pos_target_sdk for a, x in zip(action, obs.numpy())]
    )
    np.testing.assert_allclose(g1.Q0 + g1.SCALE * model.run(inp), expected, atol=1e-4, rtol=1e-5)
    bad = torch.load(checkpoint, weights_only=True)
    bad["config"]["env"]["actions"]["joint_pos"]["scale"]["left_hip_pitch_joint"] = 0.35
    torch.save(bad, checkpoint)
    with pytest.raises(ValueError, match="scale"):
        flash.export(checkpoint, tmp_path / "wrong.onnx")


def test_cache_rejects_mutation_even_at_same_size(tmp_path):
    store = tmp_path / "data"
    data.smoke_store(store)
    flash.prepare(store, smoke=True)
    ref = np.load(store / "flashmimic/reference.npy", mmap_mode="r+")
    ref[-1, -1] += 2
    ref.flush()
    with pytest.raises(ValueError, match="cache"):
        flash.assets(store, smoke=True)


def test_verified_cache_does_not_hash_the_motion_table_twice(tmp_path, monkeypatch):
    store = tmp_path / "data"
    data.smoke_store(store)
    assert flash.prepare(store, smoke=True)
    assert not flash.prepare(store, smoke=True)
    paths = []
    real = flash.sha

    def track(path):
        paths.append(path.name)
        return real(path)

    monkeypatch.setattr(flash, "sha", track)
    flash.assets(store, smoke=True)
    assert "reference.npy" not in paths


def test_leave_time_to_publish_before_each_budget():
    assert flash.next_checkpoint(49.17) == 56
    assert flash.next_checkpoint(56) == 86
    assert flash.next_checkpoint(70.23) == 86
    assert flash.next_checkpoint(1770.22) == 1796


def test_delayed_sprint_changes_only_the_training_delay():
    from flashmimic.engine.schedule import CurriculumScheduler

    before = flash.resolve(0, "flashmimic-sprint-88")
    after = flash.resolve(0, "flashmimic-sprint-88-delay")
    base, changed = before.raw_config, after.raw_config
    scheduler = CurriculumScheduler(after.schedule_config)
    for x, y in [(0, 0), (0.3, 0), (0.5, 0.075), (0.7, 0.15), (1, 0.15)]:
        assert scheduler.delay_prob_at(x) == pytest.approx(y)
        assert CurriculumScheduler(before.schedule_config).delay_prob_at(x) == 0
    for section in ("flashmimic", "env"):
        assert changed[section]["control_delay_prob"] == 0.15
        assert changed[section]["control_delay_prob_start"] == 0
        assert changed[section]["control_delay_ramp"] == [0.3, 0.7]
        for key in ("control_delay_prob", "control_delay_prob_start", "control_delay_ramp"):
            changed[section].pop(key)
            base[section].pop(key, None)
    assert base == changed
    assert "delay_prob" in flash.TELEMETRY
