"""Opt in to observing other cgroup users before dispatching another CPU replay."""

import os
import threading

import pytest
from test_parallel_queue import drain, parallel, submit

from mimicplayground import replay_capacity, replay_pool
from mimicplayground import replay_queue as queue


@pytest.fixture
def readings(monkeypatch):
    values = []

    def probe(duration, reserve):
        assert (duration, reserve) == (3.5, 4)
        v = values.pop(0)
        if isinstance(v, Exception):
            raise v
        return {"spare_cpus": abs(v), "throttled": v < 0, "used_cpus": 44 - abs(v), "seconds": duration}

    monkeypatch.setattr(replay_capacity, "_sample", probe)
    return values


FLAGS = ("--sample-seconds", "3.5", "--reserve-cpus", 4, "--workers", 8)


def test_sampled_spare_is_shared_across_parallel_children_then_remeasured(tmp_path, monkeypatch, readings):
    for i in (1, 2, 3):
        submit(tmp_path, str(i), priority=i)
    readings.extend([5.8, 7.1])
    ready = threading.Barrier(2)
    third_started = threading.Event()
    counts = {}

    def score(args):
        counts[args.run.name] = args.workers
        if args.run.name != "3":
            ready.wait(timeout=3)
        if args.run.name == "1":
            assert third_started.wait(timeout=5)
        if args.run.name == "3":
            third_started.set()
        return {}

    parallel(monkeypatch, score)
    report = drain(tmp_path, monkeypatch, *FLAGS, "--parallel-jobs", 3, "--min-workers", 2)
    assert report["counts"] == {"done": 3}
    assert counts == {"1": 3, "2": 2, "3": 5}
    assert [j["resources"]["cpu_sample"]["spare_cpus"] for j in report["jobs"]] == [5.8, 5.8, 7.1]
    assert not readings


@pytest.mark.parametrize("jobs", [1, 3])
@pytest.mark.parametrize(
    "spare", [0.85, 1.99, -7, ValueError("quota changed"), FileNotFoundError("no counter")]
)
def test_busy_or_unknown_cgroup_blocks_without_a_score_or_slot(tmp_path, monkeypatch, readings, jobs, spare):
    submit(tmp_path, "one")
    submit(tmp_path, "two")
    calls = []
    parallel(monkeypatch, lambda args: calls.append(args.workers))
    readings.extend([spare, 4.9, 3.2])
    flags = (
        *FLAGS,
        "--min-workers",
        2,
        "--parallel-jobs",
        jobs,
        "--pool",
        tmp_path / "pool",
        "--pool-cpus",
        10,
        "--pool-mib",
        20000,
    )
    result = drain(tmp_path, monkeypatch, *flags)
    assert result["counts"] == {"blocked": 1, "queued": 1}
    (item,) = [j for j in result["jobs"] if j["state"] == "blocked"]
    assert "CPU" in item["error"] and item["attempts"] == 0 and not calls
    assert not (tmp_path / "pool").exists()
    assert drain(tmp_path, monkeypatch, *flags)["counts"] == {"done": 2}
    assert sorted(calls) == ([3, 4] if jobs == 1 else [2, 2])


def test_explicit_pool_limit_and_usage_are_not_subtracted_twice(tmp_path, monkeypatch, readings):
    submit(tmp_path, "one")
    pool = tmp_path / "pool"
    readings.append(6.2)
    parallel(monkeypatch, lambda args: {"n": args.workers})
    with replay_pool.claim(pool, 8, 48000, workers=4, worker_mib=1536):
        report = drain(tmp_path, monkeypatch, *FLAGS, "--pool", pool, "--pool-cpus", 8, "--pool-mib", 48000)
    (row,) = report["jobs"]
    assert row["workers"] == row["result"]["n"] == 4


def test_latency_uses_one_sampled_core_even_if_minimum_is_larger(tmp_path, monkeypatch, readings):
    submit(tmp_path, "latency", stage="latency")
    readings.extend([0.9, 1.1])
    available = os.sched_getaffinity(0)
    parallel(monkeypatch, lambda args: {"n": args.workers})
    flags = (*FLAGS, "--latency-cpu", min(available), "--min-workers", 4)
    assert drain(tmp_path, monkeypatch, *flags)["counts"] == {"blocked": 1}
    done = drain(tmp_path, monkeypatch, *flags)
    assert done["jobs"][0]["result"] == {"n": 1} and os.sched_getaffinity(0) == available


def test_default_skips_sampling_and_invalid_durations_leave_the_queue_unchanged(
    tmp_path, monkeypatch, readings
):
    submit(tmp_path, "one")
    parallel(monkeypatch, lambda args: {"n": args.workers})
    for bad in ("nan", "inf", "-2"):
        with pytest.raises(ValueError, match="sample"):
            drain(tmp_path, monkeypatch, "--sample-seconds", bad)
        assert queue.status(tmp_path / "queue")["counts"] == {"queued": 1}
    for name in ("--reserve-cpus", "--reserve-mib", "--workers"):
        with pytest.raises(ValueError, match="allowance"):
            drain(tmp_path, monkeypatch, *FLAGS, name, -1)
        assert queue.status(tmp_path / "queue")["counts"] == {"queued": 1}
    (row,) = drain(tmp_path, monkeypatch, "--workers", 2)["jobs"]
    assert row["result"] == {"n": 2}
    assert "cpu_sample" not in row["resources"]


@pytest.mark.parametrize("jobs", [1, 2])
def test_lost_memory_during_cpu_sampling_prevents_admission(tmp_path, monkeypatch, readings, jobs):
    submit(tmp_path, "one")
    readings.append(4.5)
    calls = []
    parallel(monkeypatch, lambda args: calls.append(args.workers))

    def memory():
        return {"cpus": 48, "available_mib": 80000 if readings else 1}

    monkeypatch.setattr(queue, "limits", memory)
    report = drain(tmp_path, monkeypatch, *FLAGS, "--parallel-jobs", jobs, "--memory-wait-seconds", 0)
    (row,) = report["jobs"]
    assert row["state"] == "blocked" and row["attempts"] == 0
    assert "memory" in row["error"].lower() and not calls and not readings
