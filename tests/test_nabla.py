import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mimicplayground import data, nabla, nabla_cache, sim, train
from mimicplayground.g1 import Q0, SCALE, TRACKED

XML = Path("external/MimicNow/data/g1_description/g1_29dof.xml")


def _reference():
    x = next(data.examples())[1][:10].copy()
    x[:, 3:12] = [0, -1, 0, 1, 0, 0, 0, 0, 1]
    x[:, 12:18] = [1, 2, 3, 4, 5, 6]
    x[:, 47:] = 2.5
    x[:, 18] += np.arange(10) * 0.01
    return x


def test_reference_has_only_intrinsic_features():
    x = _reference()
    actual = nabla.reference(x[None])
    assert actual.shape == (1, 10, 68)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual[0, :, 0], np.arange(10) * 0.01, atol=1e-7)
    np.testing.assert_allclose(actual[0, :, 29:58], 0.5)
    np.testing.assert_allclose(actual[0, 0, 58:], [0, 0, -1, 2.5, -2, 3, 2, -1, 3, x[0, 2]], atol=2e-7)
    x[:, :2] += [100, -40]
    np.testing.assert_array_equal(nabla.reference(x[None]), actual)


@pytest.mark.skipif(not XML.exists(), reason="fetch pinned G1 model first")
def test_kinematics_reuses_store_velocities():
    x = _reference()
    arrays = nabla_cache.kinematics(sim.build_model(XML), x)
    assert all(a.dtype == np.float32 for a in arrays.values())
    assert arrays["body_pos"].shape == (10, len(TRACKED), 3)
    np.testing.assert_allclose(arrays["qpos"][:, 7:], x[:, 18:47])
    np.testing.assert_allclose(arrays["body_pos"][:, 0], x[:, :3])
    np.testing.assert_allclose(arrays["qvel"][0, :6], [1, 2, 3, 5, -4, 6])
    np.testing.assert_allclose(arrays["qvel"][:, 6:], x[:, 47:])
    np.testing.assert_allclose(arrays["body_ang_vel"][:, 0], x[:, 15:18])


@pytest.mark.skipif(not XML.exists(), reason="fetch pinned G1 model first")
def test_residual_and_delayed_command_are_separate(monkeypatch):
    x = next(data.examples())[1][:3].copy()
    x[:, 18] += [0, 0.01, 0.02]
    calls, poses = [], []
    original = sim.Episode.step

    class Probe:
        pose = False
        residual = True

        def predict(self, inputs):
            calls.append(inputs)
            return np.full((1, 29), 0.4), np.full((1, 29), -0.13)

    def capture(ep, *args):
        result = original(ep, *args)
        poses.append((ep.d.qpos.copy(), ep.d.ctrl.copy()))
        return result

    monkeypatch.setattr(sim.Episode, "step", capture)
    for profile in ("nominal", "delay20"):
        sim.rollouts(sim.build_model(XML), Probe(), [(5, x, Q0)], profile)
    assert len(calls) == 4
    for i in (0, 2):
        start, next_step = calls[i : i + 2]
        assert set(start) == {"history", "reference"}
        np.testing.assert_array_equal(start["history"][0], np.tile(start["history"][0, -1], (10, 1)))
        np.testing.assert_allclose(start["history"][..., 64:93], 0)
        np.testing.assert_allclose(next_step["history"][0, -1, 64:93], -0.13)
        np.testing.assert_allclose(start["reference"][0, :, 0], [0, 0.01] + [0.02] * 8, atol=1e-7)
        np.testing.assert_allclose(poses[i][1], Q0 + SCALE * 0.4)
    assert not np.allclose(poses[0][0], poses[2][0])


@pytest.mark.parametrize("invalid", [1, 8, None])
def test_policy_checks_both_residual_and_action(monkeypatch, tmp_path, invalid):
    path = tmp_path / "policy.onnx"
    np.savez(
        path.with_suffix(".check.npz"),
        history=np.zeros((8, 10, 99)),
        reference=np.zeros((8, 10, 68)),
        action=np.zeros((8, 29)),
        residual=np.ones((8, 29)),
    )

    class Session:
        def get_inputs(self):
            return [SimpleNamespace(name=n) for n in ("history", "reference")]

        def run(self, outputs, inputs):
            assert outputs == ["action", "residual"]
            n = len(inputs["history"])
            return [np.zeros((n, 29)), np.full((n, 29), 0 if invalid == n else 1)]

    monkeypatch.setattr(sim.ort, "InferenceSession", lambda *a, **kw: Session())
    if invalid:
        with pytest.raises(AssertionError):
            sim.Policy(path)
    else:
        assert sim.Policy(path).parity == 0


def test_validate_cache_and_budget(tmp_path, monkeypatch):
    store = tmp_path / "store"
    cache = tmp_path / "elsewhere"
    cache.mkdir()
    data.smoke_store(store)
    meta = json.loads((store / "library.json").read_text())
    meta["states_sha256"] = "example"
    (store / "library.json").write_text(json.dumps(meta))
    monkeypatch.setattr(nabla, "CLIPS", 4)
    monkeypatch.setattr(nabla, "FRAMES", meta["num_frames"])
    monkeypatch.setattr(nabla, "SHARD_SIZE", 2)
    clips, hashes = {}, {}
    for shard, items in nabla.shards(meta["motions"]):
        for i, c in enumerate(items):
            clips[c["name"]] = {"shard": shard, "length": 101, "offset": i * 101}
        path = cache / f"{shard}.npz"
        path.write_bytes(b"dummy")
        hashes[path.name] = data.sha(path)
    info = {
        "fps": 50,
        "bodies": TRACKED,
        "frames": 404,
        "skipped": {},
        "states_sha256": "example",
        "clips": clips,
        "sha256": hashes,
    }
    index = cache / "index.json"
    index.write_text(json.dumps(info))
    args = ("nablamimic", tmp_path, "python", store, tmp_path, 13, False)
    native = train.command(*args, "official", cache)
    budget = train.command(*args, "budget30", cache)
    assert native[native.index("--motion-lib") + 1] == str(cache)
    assert "--ws-swap" not in native and "--ckpt-every" not in native
    assert "--ws-swap" in budget and "--ckpt-every" in budget
    assert not (store / "nabla").exists()
    clips["stand"]["name_filtered"] = True
    index.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="filters"):
        nabla.validate_cache(store, cache)
    del clips["stand"]["name_filtered"]
    index.write_text(json.dumps(info))
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        nabla.validate_cache(store, cache)


def test_audit_and_deduplicate_loaded_shards(tmp_path):
    w = tmp_path / "weights"
    w.mkdir()
    row = {
        "iter": 10,
        "env_steps": 123,
        "iter_s": 0.25,
        "actor_loss": -1.0,
        "critic_loss": 3,
        "grad_norm": 0.1,
        "grad_norms": [1.0, 0.5],
        "rew_mean": 0.6,
        "engine_diag": {"nonfinite_rows": 0, "nonfinite_cotangent_rows": 0},
    }
    (w / "log.jsonl").write_text(json.dumps(row))
    (w / "working_sets.jsonl").write_text('{"shards":{"a":10}}\n{"shards":{"b":5,"a":10}}\n')
    stats = train.training_metrics(tmp_path, "nablamimic")
    assert stats["clips_loaded"] == 15 and stats["shards_loaded"] == 2
    assert stats["median_iters_s"] == 4
    row["grad_norms"][0] = float("nan")
    (w / "log.jsonl").write_text(json.dumps(row))
    with pytest.raises(ValueError, match="Nonfinite"):
        train.training_metrics(tmp_path, "nablamimic")
    (w / "HALTED").touch()
    with pytest.raises(ValueError, match="numerical"):
        train.training_metrics(tmp_path, "nablamimic")


def test_fast_set_pads_frames_and_disables_padding_starts(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("tools").resolve()))
    from nabla_train import working_set

    monkeypatch.setitem(
        sys.modules, "nablamimic.motion_lib", SimpleNamespace(KEYS=["qpos"], MotionLibrary=SimpleNamespace)
    )
    clips = {}
    for i in range(2):
        shard = f"shard_{i}"
        names = [f"m{i}a", f"m{i}b"]
        np.savez(
            tmp_path / f"{shard}.npz",
            names=names,
            starts=[0, 2],
            lengths=[2, 3],
            qpos=np.arange(5, dtype=np.float32)[:, None] + 10 * i,
        )
        clips[names[0]] = {"shard": shard, "offset": 0, "length": 2}
        clips[names[1]] = {"shard": shard, "offset": 2, "length": 3}
    library = SimpleNamespace(root=tmp_path, clips=clips, fps=50, bodies=TRACKED)
    ws = working_set(library, ["shard_1", "shard_0"], 12)
    np.testing.assert_array_equal(ws.qpos.ravel(), [10, 11, 12, 13, 14, 0, 1, 2, 3, 4, 4, 4])
    np.testing.assert_array_equal(ws.starts, [0, 2, 5, 7])
    np.testing.assert_array_equal(ws.last, [1, 1, 4, 4, 4, 6, 6, 9, 9, 9, 10, 11])
    assert ws.names == ["m1a", "m1b", "m0a", "m0b"]
    del clips["m0b"]
    with pytest.raises(ValueError, match="unfiltered"):
        working_set(library, ["shard_0"], 8)


def test_actor_checkpoint_only_after_updates(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("tools").resolve()))
    from nabla_train import Checkpoints

    model = SimpleNamespace(
        jnt_actfrcrange=np.array([[-2, 2]]),
        actuator_trnid=np.array([[0, 0]]),
        actuator_ctrlrange=np.array([[-1, 1]]),
    )
    writer = Checkpoints(model, np.array([1.0]))
    layer = [(np.ones((1, 1)), np.zeros(1))]
    actor = {"enc": layer, "dec": layer, "anchor_dec": np.zeros(6)}
    (tmp_path / "ckpt").mkdir()
    for i in [0, 7]:
        with (tmp_path / "ckpt" / f"it_{i}.tmp").open("wb") as stream:
            writer.dump({"iter": i, "actor": actor, "wall_s": i * 0.5, "env_steps": i * 10}, stream)
    assert [p.name for p in tmp_path.glob("*.npz")] == ["ckpt_000007.npz"]
    assert json.loads((tmp_path / "checkpoint_clocks.jsonl").read_text()) == {
        "updates": 7,
        "trainer_s": 3.5,
        "env_steps": 70,
    }
    with np.load(tmp_path / "ckpt_000007.npz", allow_pickle=False) as arrays:
        np.testing.assert_allclose(arrays["action_scale"], [0.5])
        np.testing.assert_allclose(arrays["enc_0_weight"], [[1.0]])


def test_prefetch_checks_order_and_activates_only_requested_shards(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.syspath_prepend(str(Path("tools").resolve()))
    import nabla_train

    shards = ["a", "b", "c"]
    cfg = SimpleNamespace(seed=8, ws_shards=2, iters=4, ws_swap=2, out=tmp_path)
    lib = SimpleNamespace(shards=shards, clips={k: {"shard": k} for k in shards})
    order = [shards[i] for i in np.random.RandomState(cfg.seed).permutation(3)]
    monkeypatch.setattr(nabla_train, "working_set", lambda library, names, cap: SimpleNamespace(names=names))
    features = lambda ws, q0: [ws.names, q0]
    with ThreadPoolExecutor(max_workers=1) as pool:
        sets = nabla_train.WorkingSets(cfg, pool, features)
        for i in range(3):
            names = [order[(2 * i + j) % 3] for j in range(2)]
            ws = sets.load(lib, names, 101)
            assert sets.goals(ws, Q0) == [names, Q0]
            rows = (tmp_path / "working_sets.jsonl").read_text().splitlines()
            assert len(rows) == i + 1
            assert list(json.loads(rows[-1])["shards"]) == names
        assert sets.pending is None
    with ThreadPoolExecutor(max_workers=1) as pool:
        sets = nabla_train.WorkingSets(cfg, pool, features)
        ws = sets.load(lib, order[:2], 101)
        sets.goals(ws, Q0)
        with pytest.raises(ValueError, match="order"):
            sets.load(lib, order[:2], 101)


def test_nabla_allocator_defaults_are_scoped_and_auditable(monkeypatch):
    from mimicplayground.train import process_environment

    for key in ("XLA_PYTHON_CLIENT_ALLOCATOR", "XLA_PYTHON_CLIENT_PREALLOCATE"):
        monkeypatch.delenv(key, raising=False)
    env = process_environment("nablamimic")
    assert env["XLA_PYTHON_CLIENT_ALLOCATOR"] == "cuda_async"
    assert env["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    assert "XLA_PYTHON_CLIENT_ALLOCATOR" not in process_environment("xmimic")
    monkeypatch.setenv("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
    assert process_environment("nablamimic")["XLA_PYTHON_CLIENT_ALLOCATOR"] == "platform"


@pytest.mark.skipif(not XML.exists(), reason="fetch pinned G1 model first")
def test_capture_tenth_decision_uses_historical_raw_actions(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("tools").resolve()))
    from nabla_capture import capture

    class Controller:
        residual = True

        def predict(self, inputs):
            return np.zeros((1, 29)), np.full((1, 29), 0.1)

    states = next(data.examples())[1]
    clips = [(i, 0, len(states), Q0) for i in range(8)]
    result = capture(sim.build_model(XML), Controller(), states, clips)
    np.testing.assert_array_equal(result["profile"][:3], sim.PROFILES)
    np.testing.assert_array_equal(result["frames"][0], states[9:19])
    np.testing.assert_allclose(result["history"][:, 0, 64:93], 0)
    np.testing.assert_allclose(result["history"][:, 1:, 64:93], 0.1)
    assert result["robot"].shape == (8, 10, 3, 3)


def test_nabla_cache_identity_includes_compiled_scene_dependencies(tmp_path):
    (tmp_path / "library.json").write_text("{}")
    scene = tmp_path / "scene.xml"
    scene.write_text('<mujoco><worldbody><include file="objects.xml"/></worldbody></mujoco>')
    part = tmp_path / "objects.xml"

    def identity(radius):
        part.write_text(f'<mujoco><geom type="sphere" size="{radius}"/></mujoco>')
        return nabla_cache.cache_identity(tmp_path, scene, {"states_sha256": "a" * 64})

    original = identity(0.5)
    assert original == identity(0.5)
    assert original["model"] != identity(0.6)["model"]
