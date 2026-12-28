import fcntl
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from mimicplayground import research
from mimicplayground.evaluate import PROTOCOL


def test_matched_changes(tmp_path):
    def command(variant):
        return research.command("python", "data", tmp_path, variant, 3, 6000, 1200)

    base, env = command("control")
    assert base[3:7] == ["--form", "bones1", "--bones_store", "data"]
    assert command("joint") == (base + ["--w_q_track", "0.3"], env)
    assert command("hard-moments") == (base + ["--practice_moments", "0:0.3,850:0.4"], env)
    generic, overrides = command("delay-control")
    assert generic == base + [
        "--wm_body",
        "",
        "--pi_body",
        "0",
        "--body_every",
        "1",
        "--body_margin",
        "0",
        "--dr_pd",
        "0.15",
        "--pi_ref_share",
        "0",
    ]
    assert not {"chain", "native", "ffistep"}.intersection(overrides["XMIMIC_FAST_OPTS"].split(","))
    delay, same = command("delay")
    assert delay == generic + ["--delay_max_substeps", "4"]
    assert same == overrides
    assert command("delay-joint") == (delay + ["--w_q_track", "0.3"], same)


@pytest.mark.parametrize("seed,updates,interval", [(-1, 5, 1), (0, 0, 2), (2, 3, 2), (0, 1, 0), (1, 100, 25)])
def test_arg_validation(seed, updates, interval):
    with pytest.raises(ValueError):
        research.command("py", "store", Path("out"), "joint", seed, updates, interval)


@pytest.mark.parametrize("deadline", ["2038-01-01T15:00", "2025-12-01T06:00+00:00"])
def test_reject_naive_and_expired(deadline):
    with pytest.raises(ValueError):
        research.deadline_seconds(deadline)


@pytest.mark.parametrize("used,util", [(0, 1), (40, 0)])
def test_busy_device(monkeypatch, used, util):
    monkeypatch.setattr(
        research.subprocess, "check_output", lambda *a, **kw: f"NVIDIA H100, 81559, GPU-123, {used}, {util}"
    )
    with pytest.raises(RuntimeError, match="occupied"):
        research.gpu_info("3")


@pytest.fixture
def job(tmp_path, monkeypatch):
    store = tmp_path / "store"
    (store / "compact").mkdir(parents=True)
    (store / "compact/meta.json").write_text("{}")
    (store / "evaluation.npz").write_bytes(b"fixture")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    monkeypatch.setenv("WANDB_API_KEY", "test")
    monkeypatch.setenv("XMIMIC_FAST_OPTS", "chain")
    monkeypatch.setattr(
        research,
        "library",
        lambda root: (
            {"states_sha256": "sha", "revision": "r", "dataset": "bones-studio/seed", "motion_count": 129514},
            None,
        ),
    )
    monkeypatch.setattr(research, "gpu_info", lambda device, grace: "H100")
    monkeypatch.setattr(research.subprocess, "check_output", lambda *a, **kw: "commit")
    monkeypatch.setattr(research, "environment", lambda *a: {})
    monkeypatch.setattr(research, "training_metrics", lambda *a: {"last_logged_iteration": 6000})
    return SimpleNamespace(
        store=store,
        out=tmp_path / "out",
        python=Path(sys.executable),
        seed=1,
        variant="delay",
        repo=tmp_path,
        lock_dir=tmp_path,
        lock_wait=0,
        interval=3000,
        updates=6000,
        deadline="2099-01-01T01:00+08:00",
    )


@pytest.mark.parametrize("missing", [False, True])
def test_completion_and_manifest(job, monkeypatch, missing):
    def monitor(cmd, root, out, env, budget):
        assert cmd[:4] == ["timeout", "-k", "7s", str(budget - 10)]
        assert env["WANDB_MODE"] == "disabled"
        assert "WANDB_API_KEY" not in env
        assert env["XMIMIC_FAST_OPTS"] == research.GENERIC_OPTS
        weights = out / "weights"
        weights.mkdir()
        (weights / "train_log.csv").write_text("iteration,wall_min\n6000,3.0\n")
        (weights / "compile.json").write_text('{"compile_s":20.5}')
        return [{"file": "ckpt_003000.npz", "seconds": 130}, {"file": "ckpt_006000.npz", "seconds": 223}][
            int(missing) :
        ]

    monkeypatch.setattr(research, "monitor", monitor)
    if missing:
        with pytest.raises(ValueError, match="Incomplete"):
            research.run(job)
    else:
        assert research.run(job)["last_logged_iteration"] == 6000
    info = json.loads((job.out / "run.json").read_text())
    if not missing:
        assert info["stats"]["reported_compile_s"] == 20.5
        assert info["stats"]["training_clock_s"] == 180
        assert info["stats"]["last_checkpoint_s"] == 223
    assert info["protocol"] != PROTOCOL
    assert info["status"] == ("failed" if missing else "completed")
    with pytest.raises(FileExistsError):
        research.run(job)


def test_gpu_lock_conflict(job):
    with (job.lock_dir / "gpu3.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            research.run(job)
        assert not job.out.exists()


def test_lock_is_retained_after_wait(tmp_path):
    lock = tmp_path / "shared.lock"
    with lock.open("a") as fd, lock.open("a") as other:
        research.lock_gpu(fd, 1, "2099-01-01T01:00+08:00")
        with pytest.raises(BlockingIOError):
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with lock.open("a") as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_lock_handoff_waits_for_driver_release(monkeypatch):
    samples = iter(["74671, 99", "74671, 0", "0, 0"])
    pauses = []
    monkeypatch.setattr(research.time, "sleep", pauses.append)
    monkeypatch.setattr(
        research.subprocess, "check_output", lambda *a, **kw: f"NVIDIA H100, 81559, GPU-123, {next(samples)}"
    )
    assert research.gpu_info("3", 2) == "NVIDIA H100, 81559, GPU-123"
    assert pauses == [0.5, 0.5]


def test_refuse_non_bones_protocol(job, monkeypatch):
    monkeypatch.setattr(
        research,
        "library",
        lambda root: ({"dataset": "mimicplayground/full323k", "motion_count": 323439}, None),
    )
    with pytest.raises(ValueError, match="BONES-SEED"):
        research.run(job)
    assert not job.out.exists()


@pytest.mark.parametrize("device", ["", "03", "3,0", "３"])
def test_unique_gpu_lock_names(job, monkeypatch, device):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", device)
    with pytest.raises(ValueError, match="physical GPU"):
        research.run(job)
    assert not job.out.exists()
