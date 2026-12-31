"""Compare tensor operations to the frozen scalar evaluator without a GPU."""

from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from mimicplayground import g1, nabla, sim

torch = pytest.importorskip("torch")
from mimicplayground import mjwarp as gpu


def sequences():
    rng = np.random.default_rng(21)
    x = rng.normal(size=(5, 11, 76)).astype("f")
    for row in x.reshape(-1, 76):
        q = rng.normal(size=4)
        r = np.empty(9)
        mj.mju_quat2Mat(r, q / np.linalg.norm(q))
        row[3:12] = r
    return x


@pytest.mark.parametrize("changed", [None, "selection", "xml_sha256"])
def test_series_reuses_verified_motion_selection_and_checks_inputs(monkeypatch, tmp_path, changed):
    import json
    import sys

    from mimicplayground.data import sha
    from mimicplayground.evaluate import save

    calls = []

    def fake(onnx, *, out, select, **kwargs):
        out.mkdir()
        calls.append((onnx, select))
        record = {"policy_sha256": onnx.parent.name, "selection": {"states": "fixed"}, "xml_sha256": "x"}
        if changed and len(calls) == 2:
            record[changed] = "different"
        save(out / "summary.json", record)
        return record

    monkeypatch.setattr(gpu, "evaluate", fake)
    monkeypatch.setattr(
        sys,
        "argv",
        ["replay", "b/policy.onnx", "a/policy.onnx", "--store", "s", "--out", str(tmp_path / "batch")],
    )
    target = tmp_path / "batch"
    index = target / "series.json"
    if changed:
        with pytest.raises(ValueError, match="changed"):
            gpu.main()
        assert not index.exists()
        return
    gpu.main()
    assert [x.parent.name for x, _ in calls] == ["b", "a"]
    assert callable(calls[0][1]) and calls[0][1] is calls[1][1]
    assert json.loads(index.read_text()) == [sha(target / n / "summary.json") for n in ("000", "001")]
    with pytest.raises(FileExistsError):
        gpu.main()


def test_both_goal_conventions_use_their_own_window():
    x = sequences()
    x[4, 3:] = x[4, 2:3]  # Clamped tail.
    frames = torch.from_numpy(x)
    np.testing.assert_allclose(gpu.goals(frames), g1.goal(x), atol=2e-6)
    np.testing.assert_allclose(
        gpu.reference(frames, frames.new_tensor(g1.Q0)), nabla.reference(x[:, :10]), atol=2e-6
    )


@pytest.mark.parametrize("profile", sim.PROFILES)
def test_start_states_and_physical_randomization_match_unbatched(profile):
    xml = Path("external/MimicNow/data/g1_description/g1_29dof.xml")
    if not xml.is_file():
        pytest.skip("requires G1 assets")
    m = sim.build_model(xml)
    x = sequences()
    clips = [
        (gid, seq[: n + 2], seq[0, 18:47] + 0.05) for n, (gid, seq) in enumerate(zip([17, 1, 0, 5, 634], x))
    ]
    a = gpu.starts(clips, profile)
    for i, clip in enumerate(clips):
        gid, frames, initial = clip
        step = sim.Episode(m, frames, initial, gid, profile)
        for key in ("kp", "kd", "friction"):
            np.testing.assert_allclose(a[key][i], getattr(step, key), atol=1e-6)
        for key in ("qpos", "qvel"):
            np.testing.assert_allclose(a[key][i], getattr(step.d, key), atol=1e-6)
        np.testing.assert_array_equal(a["delays"][i, : i + 1], step.delays)


def test_full_pose_and_action_feedback_across_reset():
    x = sequences()
    frames = torch.from_numpy(x)
    n = len(x)
    rng = np.random.default_rng(731)
    q = frames[:, 0, 18:47]
    v = torch.tensor(rng.normal(size=(n, 35)), dtype=torch.float32)
    r = frames[:, 1, 3:12].reshape(-1, 3, 3)
    h = torch.randn(n, 10, 99)
    q0 = q.new_tensor(g1.Q0)
    raw = torch.zeros_like(q)
    for t in range(2):
        prev = h.clone()
        h, pose = gpu.observe(h, raw, q, v, r, frames[:, t], q0, torch.tensor(t == 0))
        for i in range(n):
            expected = np.r_[
                q[i].numpy() - g1.Q0,
                v[i, 6:],
                v[i, 3:6],
                -r[i, 2],
                raw[i],
                (r[i].T @ frames[i, t, 3:12].reshape(3, 3))[:, :2].flatten(),
            ]
            np.testing.assert_allclose(h[i, -1], expected, atol=1e-6)
            np.testing.assert_allclose(pose[i], np.r_[r[i].flatten(), x[i, t, 3:12], x[i, t, 18:47]])
        torch.testing.assert_close(h[:, :-1], prev[:, 1:] if t else h[:, -1:].expand(-1, 9, -1))
        raw = torch.randn_like(q)


def test_cuda_replay_refuses_cpu_fallback(monkeypatch):
    monkeypatch.setattr(sim.ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    with pytest.raises(RuntimeError, match="CUDAExecutionProvider"):
        gpu.DevicePolicy(Path("missing.onnx"), 8)


@pytest.mark.parametrize(("n", "failed"), [(1, True), (4, True), (6, False)])
def test_online_metrics_match_episode_through_the_failing_step(n, failed):
    from types import SimpleNamespace

    rng = np.random.default_rng(8)
    x = sequences()[0]
    b = SimpleNamespace(
        x=x,
        pos=rng.normal(size=(6, 14, 3)),
        rot=sequences()[1, :6, 3:12].reshape(-1, 3, 3),
        feet=rng.normal(size=(6, 8, 3)),
        q=rng.normal(size=(6, 29)),
        targets=rng.normal(size=(6, 29)),
        ref=rng.normal(size=(6, 14, 3)),
        saturated=3 * n,
    )
    b.ref[:, 0] = x[1:7, :3]
    b.feet[:, 0, 2] = 0.005
    expected = sim.Episode.metrics(b, n, failed)
    total = torch.zeros((1, 8), dtype=torch.float64)
    for t in range(n):
        row = x[t + 1]
        relative = (b.ref[t] - row[:3]) @ row[3:12].reshape(3, 3)
        args = [
            b.pos[t],
            b.rot[t],
            b.q[t],
            relative,
            row,
            b.feet[t],
            b.feet[t - 1],
            b.targets[t],
            b.targets[t - 1],
        ]
        sums = gpu.statistics(
            *[torch.as_tensor(v[None]).double() for v in args], torch.tensor([3]), torch.tensor(t == 0)
        )
        total += sums
    actual = gpu.metrics(total[0].tolist(), n, 6, failed)
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        if value is None:
            assert actual[key] is None
        else:
            assert actual[key] == pytest.approx(value, rel=2e-6, abs=1e-6)


def test_strict_termination_thresholds_include_last_step():
    x = torch.zeros((4, 76), dtype=torch.float64)
    x[:, 2] = 0.75
    z = torch.tensor([1.0, 1.0001, 0.75, 0.75], dtype=torch.float64)
    zz = torch.tensor([0.8, 0.8, -0.80001, -0.8], dtype=torch.float64)
    assert gpu.failed(z, zz, x).tolist() == [False, True, True, False]


def test_reproducibility_settings_are_explicit():
    features = pytest.importorskip("mujoco_warp").DeterminismType
    assert gpu.determinism("strict") == features.ALL
    assert gpu.determinism("ordered") == features.CONTACTS | features.CONSTRAINT
    assert gpu.determinism("off") == features.NONE
    with pytest.raises(ValueError, match="determinism"):
        gpu.determinism("unknown")


@pytest.mark.parametrize("default", [24, 256])
def test_capture_grows_convex_scratch_without_disabling_overflow_checks(monkeypatch, default):
    mw = pytest.importorskip("mujoco_warp")
    from mujoco_warp._src import collision_convex

    monkeypatch.setattr(collision_convex, "MJ_MAX_EPAHORIZON", default)
    with pytest.raises(RuntimeError, match="capture failed"), gpu.convex_workspace() as edges:
        assert collision_convex.MJ_MAX_EPAHORIZON == edges == max(128, default)
        assert mw.OverflowType.ALL & mw.OverflowType.EPA_HORIZON
        raise RuntimeError("capture failed")
    assert collision_convex.MJ_MAX_EPAHORIZON == default


def test_g1_solver_and_collision_settings_match_the_cpu_v1_model():
    pytest.importorskip("mujoco_warp")
    xml = Path("external/MimicNow/data/g1_description/g1_29dof.xml")
    if not xml.is_file():
        pytest.skip("requires G1 assets")
    cpu = sim.build_model(xml)
    assert cpu.nv == 35 and not mj.mj_isSparse(cpu)
    model = gpu.replay_model(xml)
    assert model.opt.jacobian == mj.mjtJacobian.mjJAC_DENSE
    # MuJoCo 3.7 has an opt-in flag. MuJoCo 4.1 made MultiCCD opt-out.
    assert model.opt.disableflags == cpu.opt.disableflags | mj.mjtDisableBit.mjDSBL_MULTICCD
    for key in ("solver", "iterations", "tolerance", "integrator", "timestep", "cone", "impratio"):
        assert getattr(model.opt, key) == getattr(cpu.opt, key)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA-equipped MJWarp environment")
def test_graph_restarts_cleanly_and_counts_final_step_failure():
    from types import SimpleNamespace

    import warp as wp
    from mujoco_warp._src.collision_driver import prepare_collision_context

    from mimicplayground.data import examples

    xml = Path("external/MimicNow/data/g1_description/g1_29dof.xml")
    if not xml.is_file():
        pytest.skip("requires G1 assets")
    wp.init()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
        table = next(examples())[1][:8].copy()
        table[3, 2] += 1
        bounds = [(5, 0, 4, g1.Q0), (75, 5, 7, g1.Q0)]
        pi = SimpleNamespace(
            inputs={
                "history": torch.empty(2, 10, 99, device="cuda"),
                "goal": torch.empty(2, 730, device="cuda"),
            },
            outputs={"action": torch.zeros(2, 29, device="cuda")},
            pose=False,
            residual=False,
            run=lambda: None,
        )
        replay = gpu.Replay(gpu.replay_model(xml), pi, table, 2, 3)
        with gpu.convex_workspace() as edges:
            context = prepare_collision_context(replay.m, replay.d)
            assert context.epa_horizon.shape[1] == edges
            replay.capture(bounds, "nominal")
        results = replay.run(bounds, "nominal")
        assert results[5]["failed"] and results[5]["steps"] == 3
        assert not results[75]["failed"] and results[75]["steps"] == 1
        replay.run(bounds, "dr")
        changed = table[:4].copy()
        changed[3, 2] -= 1
        replay.load(changed)
        short = replay.run(bounds[:1], "nominal")
        assert set(short) == {5} and not short[5]["failed"] and short[5]["steps"] == 3
        replay.load(table)
        assert replay.run(bounds, "nominal") == results
        assert replay.run(bounds, "nominal") == results


def test_free_joint_quaternions_follow_mujoco_scalar_first_order():
    rng = np.random.default_rng(45)
    q = rng.normal(size=(20, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    expected = np.empty((len(q), 9))
    for mat, quat in zip(expected, q, strict=True):
        mj.mju_quat2Mat(mat, quat)
    np.testing.assert_allclose(gpu.rotation(torch.from_numpy(q)), expected.reshape(-1, 3, 3), atol=1e-12)


def test_experimental_report_is_disjoint_from_cpu_certification():
    from mimicplayground.catalog import BONES, for_evidence

    source = {"protocol": BONES.protocol, "scope": BONES.scope, "ids_sha256": "ids"}
    summary = gpu.report(source, [{"id": 15, "nominal": gpu.metrics([0] * 8, 3, 3, True)}], ["nominal"])
    assert summary["diagnostic_only"]
    assert summary["selection"] == source and summary["profiles"]["nominal"]["failed"] == 1
    with pytest.raises(ValueError, match="protocol"):
        for_evidence(summary["scope"], summary["protocol"])
    with pytest.raises(ValueError, match="duplicate"):
        gpu.report(source, [{"id": 15}, {"id": 15}], ["nominal"])


def test_streamed_batches_keep_global_ids_and_bound_staging_memory(tmp_path):
    x = np.vstack(sequences())
    path = tmp_path / "states.npy"
    np.save(path, x)
    bounds = [(42, 0, 4, x[0, 18:47]), (7, 10, 18, x[10, 18:47]), (15, 40, 51, x[40, 18:47])]
    it = gpu.motion_batches(path, bounds, 2)
    table, spans = next(it)
    assert table.shape == (19, 76)
    assert [s[:3] for s in spans] == [(15, 0, 11), (7, 11, 19)]
    np.testing.assert_array_equal(table, np.vstack([x[40:51], x[10:18]]))
    tail, final = next(it)
    assert np.shares_memory(tail, table)
    assert final[0][:3] == (42, 0, 4)
    np.testing.assert_array_equal(final[0][3], bounds[0][3])
    np.testing.assert_array_equal(tail, x[:4])
    with pytest.raises(StopIteration):
        next(it)
    with pytest.raises(ValueError, match="duplicate"):
        next(gpu.motion_batches(path, bounds * 2, 2))
    with pytest.raises(ValueError, match="bounds"):
        next(gpu.motion_batches(path, [(3, 0, len(x) + 1, None)], 2))
