"""Host-side admission, timing isolation and trial naming on a shared GPU machine."""

import json
import time
from argparse import ArgumentParser
from types import SimpleNamespace

import pytest

from mimicplayground import execution, train
from mimicplayground.catalog import FULL


def test_shared_cli_and_driver_release_grace(tmp_path, monkeypatch):
    parser = ArgumentParser()
    execution.configure(parser)
    defaults = parser.parse_args([])
    assert defaults.wait_seconds == 0
    assert defaults.gpu_lock is defaults.release_by is defaults.sample_gpu is None
    args = parser.parse_args(
        [
            "--gpu-lock",
            str(tmp_path / "gpu"),
            "--wait-seconds",
            "7",
            "--sample-gpu",
            "3",
            "--release-by",
            "2031-07-28T12:00:00+08:00",
        ]
    )
    assert args.sample_gpu == 3 and args.gpu_lock == tmp_path / "gpu"
    assert args.release_by == execution.timestamp("2031-07-28T04:00:00Z")
    usage = iter((74000, 310, 0))
    monkeypatch.setattr(execution, "device_mib", lambda gpu: next(usage))
    monkeypatch.setattr(execution.time, "sleep", lambda s: None)
    with execution.reserve("2", 120, lock=args.gpu_lock, wait=args.wait_seconds):
        assert next(usage, None) is None


def test_lock_is_held_across_observation_and_released_on_failure(tmp_path, monkeypatch):
    lock = tmp_path / "gpu0.lock"
    now = time.time()
    samples = []

    def usage(gpu):
        samples.append(gpu)
        return 0

    monkeypatch.setattr(execution, "device_mib", usage)
    with (
        pytest.raises(ValueError, match="deliberate"),
        execution.reserve("0", 150, lock=lock, deadline=now + 300),
    ):
        with pytest.raises(TimeoutError, match="lock"), execution.reserve("0", 150, lock=lock):
            pytest.fail("entered a busy GPU")
        raise ValueError("deliberate")
    with execution.reserve("0", 150, lock=lock):
        assert samples == ["0", "0"]
    assert lock.exists()


def test_busy_device_and_budget_overrun_never_start(tmp_path, monkeypatch):
    lock = tmp_path / "gpu0.lock"
    monkeypatch.setattr(execution, "device_mib", lambda gpu: 2400)
    with pytest.raises(RuntimeError, match="2400"), execution.reserve("0", 100, lock=lock):
        pytest.fail()
    with (
        pytest.raises(TimeoutError, match="release"),
        execution.reserve("0", 100, deadline=time.time() + 100, lock=lock),
    ):
        pytest.fail()
    assert execution.timestamp("2026-12-29T17:55:00+08:00") == execution.timestamp("2026-12-29T09:55:00Z")
    for value in ("2026-12-29 10:00", "2026-12-29", "invalid"):
        with pytest.raises(ValueError, match="timezone"):
            execution.timestamp(value)


def test_waiting_for_lock_does_not_use_the_next_job_budget(tmp_path, monkeypatch):
    lock = tmp_path / "gpu1.lock"
    monkeypatch.setattr(execution, "device_mib", lambda gpu: 1)
    now = time.time()
    monkeypatch.setattr(execution.time, "time", lambda: now)

    def delayed(seconds):
        nonlocal now
        now += 44

    monkeypatch.setattr(execution.time, "sleep", delayed)
    with (
        execution.reserve("1", 360, lock=lock),
        pytest.raises(TimeoutError, match="release"),
        execution.reserve("1", 360, lock=lock, wait=50, deadline=now + 400),
    ):
        pytest.fail()


def test_telemetry_keeps_low_utilization_samples_and_audit_gaps(tmp_path):
    f = tmp_path / "gpu.csv"
    f.write_text("0, 0, 68.1\ninvalid\n100, 57012, 420.88\n77, 41000, [N/A]\n101, 1, 0\n")
    assert execution.metrics(f) == {
        "samples": 3,
        "invalid_samples": 2,
        "utilization_mean_pct": 59.0,
        "peak_sampled_mib": 57012,
    }
    f.write_text("")
    assert execution.metrics(f) == {"samples": 0, "invalid_samples": 0}


def test_study_duration_and_layout_are_explicit(tmp_path):
    root = tmp_path / "repo"
    (root / "configs").mkdir(parents=True)
    (root / "configs/mimicnow.yaml").write_text("seed: 5\n")
    args = (root, "python", tmp_path, tmp_path, 2, False, "study")
    pm = train.command("partymimic", *args, dataset=FULL, duration=3600, layout="stream-fp32")
    assert "--stream-fp32" in pm and "--compact-qd" not in pm
    assert pm[pm.index("--iterations") + 1] == "1000000"
    packed = train.command("partymimic", *args, duration=120, layout="compact-qd")
    assert "--compact-qd" in packed
    xm = train.command("xmimic", *args, duration=3600)
    assert "--ckpt_every" in xm
    mn = train.command("mimicnow", *args, duration=3600, layout="stream")
    assert mn[1].endswith("mimicnow_stream.py")
    assert mn[mn.index("--max-wall-seconds") + 1] == "3600"
    assert train.yaml.safe_load((tmp_path / "recipe.yaml").read_text())["checkpoint_seconds"][-1] == 3570
    with pytest.raises(ValueError):
        train.command("mimicnow", *args, duration=3600, layout="compact-qd")
    with pytest.raises(ValueError):
        train.command("nablamimic", *args, duration=3600)
    for recipe in ("official", "budget30"):
        with pytest.raises(ValueError):
            train.command("partymimic", *args[:-1], recipe, duration=3600)
        with pytest.raises(ValueError):
            train.command("partymimic", *args[:-1], recipe, layout="stream-fp32")


def test_trial_manifest_stays_unranked_even_at_exactly_thirty_minutes(tmp_path, monkeypatch):
    args = SimpleNamespace(
        method="partymimic",
        seed=0,
        smoke=False,
        python=tmp_path / "python",
        repo=tmp_path,
        store=tmp_path,
        out=tmp_path / "run",
        recipe="study",
        duration=1800,
        layout="stream-fp32",
        cache=None,
        gpu_lock=tmp_path / "test.lock",
        wait_seconds=0,
        release_by=None,
        sample_gpu=None,
    )
    (tmp_path / "evaluation.npz").touch()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setattr(
        train,
        "library",
        lambda p: (
            {
                "dataset": FULL.dataset,
                "revision": FULL.revision,
                "index_sha256": "index",
                "names_sha256": "names",
                "states_sha256": "states",
            },
            None,
        ),
    )
    monkeypatch.setattr(train, "sha", lambda p: "hash")
    monkeypatch.setattr(train, "environment", lambda *a: {})
    monkeypatch.setattr(execution, "device_mib", lambda gpu: 0)
    monkeypatch.setattr(train.subprocess, "check_output", lambda *a, **kw: "H100, 81920, GPU-A")

    def observe(cmd, root, out, env, budget):
        with pytest.raises(TimeoutError), execution.reserve("2", budget, lock=args.gpu_lock):
            pytest.fail()
        assert budget == 1800 and "--stream-fp32" in cmd
        return [{"seconds": 42}]

    monkeypatch.setattr(train, "monitor", observe)
    train.train(args)
    info = json.loads((args.out / "run.json").read_text())
    assert info["recipe"] == "study" and info["timing_eligible"] is False
    assert info["training_reference"] == "stream-fp32"
    assert info["started_utc"] <= info["finished_utc"]
    assert info["gpu_wait_s"] >= 0
    assert info["status"] == "completed"
    args.layout = args.duration = None
    for recipe in ("official", "budget30"):
        args.recipe = recipe
        args.out = tmp_path / recipe
        train.train(args)
        ranked = json.loads((args.out / "run.json").read_text())
        assert ranked["training_reference"] == "stream-fp32"
        assert ranked["recipe"] == recipe and ranked.get("timing_eligible", True)
