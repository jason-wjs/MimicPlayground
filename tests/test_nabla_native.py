import json
import sys
from pathlib import Path

import pytest

from mimicplayground.data import sha
from mimicplayground.evaluate import save


@pytest.fixture
def native(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("tools").resolve()))
    import nabla_native

    weights = tmp_path / "weights"
    (weights / "ckpt").mkdir(parents=True)
    save(
        tmp_path / "run.json",
        {
            "status": "validating",
            "recipe": "native6h",
            "seed": 2,
            "timing_eligible": False,
            "budget_s": 21600,
            "observer_limit_s": 22800,
            "commit": nabla_native.REVISION,
        },
    )
    save(
        weights / "config.json",
        {
            "git_commit": nabla_native.REVISION,
            "git_dirty": False,
            "seed": 2,
            "hours": 6,
            "devices": 1,
            "num_envs": 4096,
            "horizon": 64,
            "ws_shards": 8,
            "ws_swap": 2000,
            "ckpt_every": 250,
            "lr_decay_steps": 52000,
            "resume": None,
        },
    )
    actor = weights / "ckpt_041234.npz"
    actor.write_bytes(b"actor")
    (weights / "ckpt/it_041234.pkl").write_bytes(b"opaque")
    (weights / "DONE").write_text("41234")
    (weights / "checkpoint_clocks.jsonl").write_text(
        json.dumps({"updates": 41234, "trainer_s": 21600.2, "env_steps": 41234 * 4096 * 64}) + "\n"
    )
    save(tmp_path / "checkpoints.json", [{"file": actor.name, "sha256": sha(actor), "seconds": 21760}])
    monkeypatch.setattr(nabla_native, "training_metrics", lambda out: {"last_logged_iteration": 41230})
    return nabla_native


def test_native_requires_validation_for_publication(tmp_path, native):
    metrics = native.finish(tmp_path)
    info = json.loads((tmp_path / "run.json").read_text())
    assert info["training_metrics"] == metrics
    assert info["native_updates"] == 41234
    assert info["status"] == "completed"
    assert info["timing_eligible"] is False
    assert sha(tmp_path / "native_timeline.json") == info["native_timeline_sha256"]
    with pytest.raises(ValueError, match="pending"):
        native.finish(tmp_path)


def test_native_launcher_forwards_gpu_reservation(tmp_path, native, monkeypatch):
    lock = tmp_path / "gpu.lock"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "nabla_native.py",
            "--store",
            "store",
            "--out",
            str(tmp_path),
            "--python",
            "python",
            "--gpu-lock",
            str(lock),
            "--wait-seconds",
            "150",
            "--release-by",
            "2030-01-01T00:00:00+00:00",
            "--sample-gpu",
            "2",
        ],
    )

    def launch(args, *, native_nabla):
        assert native_nabla and args.recipe == "official" and args.method == "nablamimic"
        assert args.gpu_lock == lock
        assert args.wait_seconds == 150 and args.sample_gpu == 2
        assert args.release_by == 1893456000
        return {}

    monkeypatch.setattr(native.subprocess, "check_output", lambda *a, **kw: native.REVISION)
    monkeypatch.setattr(native.subprocess, "run", lambda *a, **kw: None)
    monkeypatch.setattr(native, "train", launch)
    native.main()
    assert json.loads((tmp_path / "run.json").read_text())["status"] == "completed"


def test_checkpoint_clocks_keep_separate_cutoffs(native):
    records, stamps = [], []
    for i, elapsed in enumerate([1740.0, 1810.0, 10810.0, 21610.0, 21651.0], 1):
        records.append({"file": f"ckpt_{i:06d}.npz", "seconds": elapsed, "sha256": str(i)})
        stamps.append({"updates": i, "trainer_s": elapsed - 50, "env_steps": i * 4096 * 64})
    clocks = native.timeline(records, stamps)
    assert clocks["timing_eligible"] is False
    assert clocks["final"] == records[-1]["file"]
    for i, limit in enumerate(("1800", "10800", "21600")):
        assert clocks["last_at_or_before"]["observer_s"][limit] == records[i]["file"]
        assert clocks["last_at_or_before"]["trainer_s"][limit] == records[i + 1]["file"]
    with pytest.raises(ValueError):
        native.timeline(records, stamps[:-1])
    stamps[1]["trainer_s"] = 100
    with pytest.raises(ValueError, match="clocks"):
        native.timeline(records, stamps)


@pytest.mark.parametrize(
    "failure", ["timeout", "short", "trainer_short", "steps", "checksum", "recipe", "iteration", "diverged"]
)
def test_native_rejects_incomplete_results(tmp_path, native, failure, monkeypatch):
    w = tmp_path / "weights"
    if failure == "timeout":
        (w / "DONE").unlink()
    elif failure == "short":
        path = tmp_path / "checkpoints.json"
        save(path, [json.loads(path.read_text())[0] | {"seconds": 1800}])
    elif failure == "trainer_short":
        path = w / "checkpoint_clocks.jsonl"
        path.write_text(json.dumps(json.loads(path.read_text()) | {"trainer_s": 21599.9}) + "\n")
    elif failure == "steps":
        path = w / "checkpoint_clocks.jsonl"
        path.write_text(json.dumps(json.loads(path.read_text()) | {"env_steps": 1}) + "\n")
    elif failure == "checksum":
        (w / "ckpt_041234.npz").write_bytes(b"changed")
    elif failure == "recipe":
        path = w / "config.json"
        save(path, json.loads(path.read_text()) | {"ws_swap": 320})
    elif failure == "iteration":
        (w / "DONE").write_text("41230")
    elif failure == "diverged":
        from mimicplayground.nabla import training_metrics

        (w / "DIVERGED").touch()
        monkeypatch.setattr(native, "training_metrics", training_metrics)
    with pytest.raises((ValueError, FileNotFoundError)):
        native.finish(tmp_path)
    assert json.loads((tmp_path / "run.json").read_text())["status"] == "failed"
