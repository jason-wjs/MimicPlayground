import json
from pathlib import Path

import numpy as np
import pytest

from mimicplayground import execution, nabla, nabla_full
from mimicplayground.catalog import BONES
from mimicplayground.data import sha
from mimicplayground.evaluate import save


def dump(path, items):
    path.write_text("".join(json.dumps(item) + "\n" for item in items))


@pytest.fixture
def trial(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("tools").resolve()))
    from nabla_resources import report

    root = tmp_path / "private-run"
    w = root / "weights"
    w.mkdir(parents=True)
    env = {"XLA_PYTHON_CLIENT_ALLOCATOR": "bfc", "JAX_COMPILATION_CACHE_DIR": str(tmp_path)}
    save(root / "environment.json", {"variables": env})
    save(
        w / "config.json",
        {
            "git_commit": nabla_full.REVISION,
            "git_dirty": False,
            "seed": 2,
            "ws_shards": 8,
            "ws_swap": 320,
            "ckpt_every": 64,
        },
    )
    order = np.random.RandomState(2).permutation(65)
    sets = [
        {
            "shards": {
                f"shard_{k:05d}": min(nabla.SHARD_SIZE, nabla.CLIPS - int(k) * nabla.SHARD_SIZE)
                for k in order[i : i + 8]
            },
            "wait_s": 100 if i == 0 else 0.125,
        }
        for i in (0, 8)
    ]
    dump(w / "working_sets.jsonl", sets)
    count = sum(sets[-1]["shards"].values())
    (root / "train.log").write_text(f"update 320: working set 1 ({count} clips) in 4.1 s\n")
    row = {
        "actor_loss": 0.2,
        "critic_loss": 0.3,
        "grad_norm": 0.1,
        "grad_norms": [0.1],
        "rew_mean": 0.4,
        "iter_s": 0.4,
        "engine_diag": {"nonfinite_rows": 0, "nonfinite_cotangent_rows": 0, "replay_mismatch_worlds": 0},
    }
    log = [dict(row, iter=i, env_steps=(i + 1) * 262144, wall_s=(i + 1) * 0.4) for i in range(0, 321, 10)]
    log[0]["gpu_mem_gb"] = {"peak_bytes_in_use": 60, "pool_bytes": 76.52}
    log[10]["gpu_mem_gb"] = {"peak_bytes_in_use": 61.17, "pool_bytes": 76.52}
    dump(w / "log.jsonl", log)
    records, clocks = [], []
    for i in range(64, 321, 64):
        actor = w / f"ckpt_{i:06d}.npz"
        actor.write_bytes(str(i).encode())
        records.append({"file": actor.name, "seconds": i * 0.4 + 42, "sha256": sha(actor)})
        clocks.append({"updates": i, "env_steps": i * 262144, "trainer_s": i * 0.4})
    dump(w / "checkpoint_clocks.jsonl", clocks)
    save(root / "checkpoints.json", records)
    (root / "gpu.csv").write_text("35, 73400, 110\n98, 75481, 660\n")
    info = {
        "method": "nablamimic",
        "scope": BONES.scope,
        "protocol": BONES.protocol,
        "status": "completed",
        "recipe": "budget30",
        "seed": 2,
        "budget_s": 1800,
        "commit": nabla_full.REVISION,
        "started_utc": "2026-12-29T00:00:00Z",
        "finished_utc": "2026-12-29T00:30:01Z",
        "gpu_sample_interval_s": 2,
        "telemetry": execution.metrics(root / "gpu.csv"),
    }
    save(root / "run.json", info)
    usage = tmp_path / "private-run.resources.json"
    save(
        usage,
        {
            "exit_code": 0,
            "launch_utc": "2026-12-28T23:59:59Z",
            "elapsed_s": 1803,
            "largest_child_peak_rss_kib": 30 * 2**20,
        },
    )
    return report, root, usage


def test_resource_summary_distinguishes_memory_scopes_and_clocks(trial):
    report, run, usage = trial
    result = report(run, host=usage)
    assert result["jax_allocator"] == "bfc"
    assert result["jax_memory_records"] == 2
    assert result["jax_logged_peak_live_gib"] == round(61.17e9 / 2**30, 2)
    assert result["jax_sampled_pool_peak_gib"] == round(76.52e9 / 2**30, 2)
    assert result["gpu_process_sampled_peak_mib"] is None
    assert result["gpu_device_sampled_peak_mib"] == 75481
    assert result["gpu_device_mean_utilization_pct"] == 66.5
    assert result["host_largest_child_peak_rss_gib"] == 30
    assert result["last_save_update"] == 320
    assert result["last_save_observer_s"] == 170
    assert result["last_save_trainer_s"] == 128
    assert result["logged_updates_per_trainer_s"] == 2.5
    assert result["first_save_observer_minus_trainer_s"] == pytest.approx(42)
    assert result["prefetch_wait_after_initial_total_s"] == 0.125
    assert result["exchanges_rounded_total_s"] == 4.1
    assert "private-run" not in json.dumps(result)
    assert str(run.parent) not in json.dumps(result)


def test_historical_run_without_sampling_does_not_claim_zero_memory(trial):
    report, run, _ = trial
    info = json.loads((run / "run.json").read_text())
    del info["telemetry"], info["gpu_sample_interval_s"]
    save(run / "run.json", info)
    (run / "gpu.csv").unlink()
    (run / "weights/checkpoint_clocks.jsonl").unlink()
    result = report(run)
    assert result["first_save_observer_minus_trainer_s"] is None
    assert result["last_save_trainer_s"] is None
    assert result["gpu_device_sampled_peak_mib"] is None
    assert result["host_largest_child_peak_rss_gib"] is None
    assert result["jax_logged_peak_live_gib"] > 0


@pytest.mark.parametrize(
    "file,pattern,replacement",
    [
        ("gpu.csv", "75481", "75482"),
        ("train.log", "update 320", "update 160"),
        ("train.log", "working set 1", "working set 2"),
        ("weights/working_sets.jsonl", "0.125", "-0.1"),
        ("weights/log.jsonl", "61.17", "NaN"),
        ("weights/ckpt_000320.npz", "320", "321"),
        ("weights/checkpoint_clocks.jsonl", '"updates": 64', '"updates": 65'),
        ("run.json", "completed", "failed"),
        ("run.json", "00:30:01", "00:02:00"),
        ("run.json", "budget30", "official"),
        ("environment.json", "bfc", "/invented/private/path"),
    ],
)
def test_resource_summary_rejects_inconsistent_evidence(trial, file, pattern, replacement):
    report, run, _ = trial
    path = run / file
    raw = path.read_text()
    assert pattern in raw
    path.write_text(raw.replace(pattern, replacement))
    with pytest.raises(ValueError):
        report(run)


def test_rejects_mispaired_host_rss(trial):
    report, run, usage = trial
    with pytest.raises(ValueError, match="Host usage"):
        report(run, host=usage.rename(usage.with_name("different.resources.json")))
