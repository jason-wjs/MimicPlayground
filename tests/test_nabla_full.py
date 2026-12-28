import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mimicplayground import data, full, nabla
from mimicplayground import nabla_full as study
from mimicplayground.catalog import BONES, FULL
from mimicplayground.evaluate import save


@pytest.fixture
def cli(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("tools").resolve()))
    import nabla_full_study

    return nabla_full_study


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    store = tmp_path / "store"
    store.mkdir()
    clips = []
    pos = 0
    for i in range(9):
        n = i + 2
        clips.append({"name": str(i), "resampled_frames": n, "start": pos, "end_inclusive": pos + n - 1})
        pos += n
    np.save(store / "states.npy", next(data.examples())[1][:pos])
    (store / "evaluation.npz").touch()
    monkeypatch.setattr(study, "FULL", replace(FULL, clips=len(clips), frames=pos))
    monkeypatch.setattr(nabla, "SHARD_SIZE", 2)
    monkeypatch.setattr(full, "library", lambda root: ({"motions": clips}, None))
    monkeypatch.setattr(
        study, "scene", lambda repo: Path("external/MimicNow/data/g1_description/g1_29dof.xml").resolve()
    )
    return store, clips


def test_plan_uses_padded_capacity_and_next_save(tiny):
    _, clips = tiny
    plan = study.plan(clips)
    counts = [sum(c["resampled_frames"] for c in group) for _, group in nabla.shards(clips)]
    assert plan["shards"] == 5
    assert plan["capacity_frames"] == sum(sorted(counts)[-4:])
    assert plan["cache_array_bytes"] == sum(counts) * 1012
    assert plan["max_replay_rows_per_set"] == 161
    assert plan["first_all_shards_update"] == 64
    assert plan["first_save_after_all_shards_update"] == 128
    with pytest.raises(ValueError, match="complete"):
        study.plan(clips[:-1])


def test_full_cache_rejects_stale_and_filtered_entries(tmp_path, tiny):
    _, clips = tiny
    index = study._identity() | {"sha256": {}, "clips": {}}
    path = tmp_path / "index.json"
    for shard, items in nabla.shards(clips):
        file = tmp_path / f"{shard}.npz"
        file.write_bytes(shard.encode())
        index["sha256"][file.name] = data.sha(file)
        offset = 0
        for c in items:
            n = c["resampled_frames"]
            index["clips"][c["name"]] = {"shard": shard, "offset": offset, "length": n}
            offset += n
    save(path, index)
    assert study.validate_cache(clips, tmp_path, 1) == data.sha(path)
    save(path, index | {"states_sha256": "other"})
    with pytest.raises(ValueError, match="unfiltered"):
        study.validate_cache(clips, tmp_path, 1)
    index["clips"]["0"]["floating"] = True
    save(path, index)
    with pytest.raises(ValueError, match="boundary"):
        study.validate_cache(clips, tmp_path, 1)
    del index["clips"]["0"]["floating"]
    save(path, index)
    file.write_bytes(b"changed shard")
    with pytest.raises(ValueError, match="checksum"):
        study.validate_cache(clips, tmp_path, 1)


def test_cache_converts_all_frames_without_resampling(tmp_path, tiny):
    store, clips = tiny
    if not study.scene(tmp_path).is_file():
        pytest.skip("fetch the G1 test model first")
    cache = tmp_path / "cache"
    summary = study.prepare(store, tmp_path, cache, 1)
    assert summary == study.plan(clips)
    study.validate_cache(clips, cache, 1)
    states = np.load(store / "states.npy")
    for shard, group in nabla.shards(clips):
        with np.load(cache / f"{shard}.npz") as arrays:
            expected = np.concatenate([states[c["start"] : c["end_inclusive"] + 1] for c in group])
            np.testing.assert_array_equal(arrays["qpos"][:, 7:], expected[:, 18:47])
            np.testing.assert_array_equal(arrays["qvel"][:, 6:], expected[:, 47:])


def _fake_run(run, *, last=2624, probe=False, control=False):
    weights = run / "weights"
    weights.mkdir()
    cfg = {
        "git_commit": study.REVISION,
        "git_dirty": False,
        "seed": 3,
        "ws_shards": 4,
        "ws_swap": 64,
        "ckpt_every": 64,
        "devices": 1,
        "num_envs": 4096,
        "collect_envs": 4096,
        "replay_steps": 1000,
        "utd": 0.4,
        "horizon": 64,
        "lr_decay_steps": 52000,
        "hours": 6,
        "iters": 352 if probe else 400000,
        "physics": "engine",
        "hist_len": 10,
        "residual_action": True,
        "anchor_to_decoder": True,
        "obs_mode": "anchor_ori",
        "resume": None,
    }
    save(weights / "config.json", cfg)
    shards = 65 if control else 162
    order = np.random.RandomState(3).permutation(shards).tolist()
    with (weights / "working_sets.jsonl").open("w") as stream:
        for i in range(last // 64 + 1):
            ids = [order[(i * 4 + j) % shards] for j in range(4)]
            tail = 1514 if control else 1439
            row = {f"shard_{k:05d}": tail if k == shards - 1 else 2000 for k in ids}
            print(json.dumps({"shards": row}), file=stream)
    with (weights / "log.jsonl").open("w") as stream:
        for i in range(0, last, 10):
            print(
                json.dumps(
                    {
                        "iter": i,
                        "iter_s": 0.4,
                        "env_steps": (i + 1) * 4096 * 64,
                        "replay_fill": (1 + int((i % 64 + 1) / 0.4)) * 4096,
                        "actor_loss": 1.0,
                        "critic_loss": 1.0,
                        "grad_norm": 0.1,
                        "grad_norms": [0.1],
                        "rew_mean": 0.9,
                        "engine_diag": {
                            "nonfinite_rows": 0,
                            "nonfinite_cotangent_rows": 0,
                            "replay_mismatch_worlds": 0,
                        },
                    }
                ),
                file=stream,
            )
    records = []
    for step in [*range(64, last, 64), last]:
        path = weights / f"ckpt_{step:06d}.npz"
        path.write_bytes(str(step).encode())
        records.append({"file": path.name, "seconds": step / 2, "sha256": data.sha(path)})
    save(run / "checkpoints.json", records)
    if probe:
        (weights / "DONE").write_text(str(last))
    return weights


@pytest.mark.parametrize("last", [2496, 2560, 2624, 2816])
def test_partial_coverage_and_first_actor_after_wrap(tmp_path, last):
    _fake_run(tmp_path, last=last)
    result = study.audit(tmp_path, 3, False)
    assert result["shards_loaded"] == min(162, (last // 64 + 1) * 4)
    assert result["last_actor_shards_available"] == min(162, last // 64 * 4)
    assert (result["last_actor_clips_available"] == 323439) == (last >= 2624)
    assert result["first_all_shards_update"] == (2560 if last >= 2560 else None)
    assert result["first_all_shards_save_s"] == (1312 if last >= 2624 else None)
    assert result["max_logged_replay_rows"] == 158


def test_reject_missing_final_handoff_even_when_its_update_has_no_log_yet(tmp_path):
    weights = _fake_run(tmp_path, last=2560)
    log = weights / "working_sets.jsonl"
    log.write_text("".join(log.read_text().splitlines(keepends=True)[:-1]))
    with pytest.raises(ValueError, match="working-set count"):
        study.audit(tmp_path, 3, False)


def test_matched_bones_control_requires_the_full_prefix(tmp_path, monkeypatch):
    path = tmp_path / "library.json"
    path.write_bytes(b"unrelated BONES")
    with pytest.raises(ValueError, match="prefix"):
        study.library(tmp_path, bones_control=True)
    monkeypatch.setattr(full, "PREFIX_SHA", data.sha(path))
    fixture = {"revision": "local-v003", "states_sha256": "different"}
    monkeypatch.setattr(data, "library", lambda *a, **kw: (fixture, None))
    with pytest.raises(ValueError, match="states"):
        study.library(tmp_path, bones_control=True)
    fixture["states_sha256"] = full.PREFIX_STATES_SHA
    assert study.library(tmp_path, bones_control=True) == fixture


@pytest.mark.parametrize("last", [1024, 1088])
def test_bones_control_rotates_at_the_same_rate_on_fewer_shards(tmp_path, last):
    _fake_run(tmp_path, last=last, control=True)
    stats = study.audit(tmp_path, 3, False, bones_control=True)
    assert stats["clips_loaded"] == BONES.clips
    assert stats["first_all_shards_update"] == 1024
    assert stats["last_actor_shards_available"] == (65 if last == 1088 else 64)
    assert stats["first_all_shards_save_s"] == (544 if last == 1088 else None)
    with pytest.raises(ValueError, match="shard order"):
        study.audit(tmp_path, 3, False)


@pytest.mark.parametrize("error", ["seed", "timing", "sha", "diag", "shards", "done", "collector"])
def test_probe_rejects_inconsistent_training(tmp_path, error):
    weights = _fake_run(tmp_path, last=352, probe=True)
    assert study.audit(tmp_path, 3, True)["shards_loaded"] == 24
    if error == "timing":
        f = tmp_path / "checkpoints.json"
        rows = json.loads(f.read_text())
        rows[-1]["seconds"] = 1800.001
        save(f, rows)
    elif error == "sha":
        (weights / "ckpt_000192.npz").write_bytes(b"tampered")
    elif error == "diag":
        f = weights / "log.jsonl"
        f.write_text(f.read_text().replace('"replay_mismatch_worlds": 0', '"replay_mismatch_worlds": 1', 1))
    elif error == "shards":
        f = weights / "working_sets.jsonl"
        f.write_text(f.read_text().replace("2000", "1999", 1))
    elif error == "done":
        (weights / "DONE").write_text("320")
    elif error == "collector":
        f = weights / "log.jsonl"
        f.write_text(f.read_text().replace('"replay_fill": 12288', '"replay_fill": 4096', 1))
    with pytest.raises(ValueError):
        study.audit(tmp_path, 2 if error == "seed" else 3, True)


@pytest.mark.parametrize("probe", [False, True])
@pytest.mark.parametrize("control", [False, True])
def test_study_uses_shared_observer_and_disables_ranking(tmp_path, cli, probe, control, monkeypatch):
    args = SimpleNamespace(
        repo=tmp_path,
        out=tmp_path / "run",
        seed=3,
        cache=tmp_path,
        python=Path("/python"),
        store=tmp_path,
        workers=1,
        gpu_lock=None,
        sample_gpu=None,
        wait_seconds=0,
        release_by=None,
        probe=probe,
        bones_control=control,
    )
    (tmp_path / "evaluation.npz").touch()
    (tmp_path / "index.json").touch()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(cli.subprocess, "check_output", lambda *a, **kw: "H100, 81920, uuid")
    monkeypatch.setattr(study, "scene", lambda root: None)
    dataset = BONES if control else FULL
    recipe = "bones-fast-rotation" if control else "full-fast-rotation"
    meta = {
        "revision": "local-v003" if control else FULL.revision,
        "states_sha256": full.PREFIX_STATES_SHA if control else full.STATES_SHA,
        "motions": [],
    }
    monkeypatch.setattr(study, "library", lambda *a, **kw: meta)
    monkeypatch.setattr(study, "plan", lambda *a, **kw: {})
    monkeypatch.setattr(nabla, "validate_cache", lambda *a: None)
    monkeypatch.setattr(study, "validate_cache", lambda *a: data.sha(tmp_path / "index.json"))
    monkeypatch.setattr(cli.train, "environment", lambda *a: {})

    def monitor(cmd, root, out, env, budget):
        info = json.loads((out / "run.json").read_text())
        assert info["status"] == "running" and info["timing_eligible"] is False
        assert info["scope"] == dataset.scope and info["protocol"] == dataset.protocol
        assert info["states"] == meta["states_sha256"] and info["revision"] == meta["revision"]
        assert info["fixture_sha256"] == data.sha(tmp_path / "evaluation.npz")
        assert ("names_sha256" in info) != control
        assert info["recipe"] == recipe + ("-probe" if probe else "")
        assert ("--iters" in cmd) == probe
        assert cmd[cmd.index("--ws-shards") :][:6] == [
            "--ws-shards",
            "4",
            "--ws-swap",
            "64",
            "--ckpt-every",
            "64",
        ]
        assert budget == 1800
        _fake_run(out, last=352 if probe else 2624, probe=probe, control=control)
        return json.loads((out / "checkpoints.json").read_text())

    monkeypatch.setattr(cli.train, "monitor", monitor)
    cli.run(args)
    info = json.loads((args.out / "run.json").read_text())
    assert info["status"] == "completed" and info["timing_eligible"] is False
    with pytest.raises(FileExistsError):
        cli.run(args)

    # The shared store and private probes stay separate. The exporter and
    # existing BONES capture CLI retain their original digest and guards.
    import nabla_capture

    from mimicplayground import sim

    record = json.loads((args.out / "checkpoints.json").read_text())[-1]
    folder = args.out / "eval" / record["file"]
    folder.mkdir(parents=True)
    policy = folder / "policy.onnx"
    policy.write_bytes(b"policy")
    checks = policy.with_suffix(".check.npz")
    checks.write_bytes(b"fixture")
    save(
        folder / "export.json", record | {"policy_sha256": data.sha(policy), "check_sha256": data.sha(checks)}
    )
    np.save(tmp_path / "states.npy", np.zeros((4, 76)))
    sample = SimpleNamespace(
        run=args.out, store=tmp_path, xml=tmp_path / "index.json", out=tmp_path / "sample.npz"
    )
    identity = info | {"ids_sha256": "quick"}
    monkeypatch.setattr(cli, "selection", lambda *a: (identity, []))
    monkeypatch.setattr(sim, "Policy", lambda p: p)
    monkeypatch.setattr(sim, "build_model", lambda p: p)
    monkeypatch.setattr(nabla_capture, "capture", lambda *a: {"clip": np.arange(8)})
    assert cli.capture(sample)["probe_sha256"] == data.sha(sample.out)
    assert sample.out.stat().st_mode & 0o077 == 0
    with pytest.raises(FileExistsError):
        cli.capture(sample)
    identity["states"] = "changed"
    with pytest.raises(ValueError, match="store differs"):
        cli.capture(sample)
