"""Use independent CPU jobs to fill idle workers without changing replay batches."""

import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import pytest

from mimicplayground import cli
from mimicplayground import replay_queue as queue
from mimicplayground.evaluate import save


def submit(tmp, name, *, priority=10, state="completed", stage="dev"):
    run = tmp / name
    run.mkdir(exist_ok=True)
    save(run / "run.json", {"status": state})

    return queue.add(
        argparse.Namespace(
            directory=tmp / "queue",
            run=run,
            python=Path(sys.executable),
            store=tmp,
            xml=tmp / "g1",
            batch=96,
            select=None,
            stage=stage,
            priority=priority,
            smoke=False,
            reuse_nominal=False,
        )
    )


def drain(tmp, monkeypatch, *options):
    buf = StringIO()
    args = ["mplay", "queue", "run", str(tmp / "queue"), *map(str, options)]
    monkeypatch.setattr(sys, "argv", args)
    with redirect_stdout(buf):
        cli.main()
    return json.loads(buf.getvalue())


def parallel(monkeypatch, score, memory=80000):
    from mimicplayground import replay_parallel

    monkeypatch.setattr(replay_parallel, "_executor", lambda n, lock: ThreadPoolExecutor(max_workers=n))
    monkeypatch.setattr(queue, "limits", lambda: {"cpus": 48, "available_mib": memory})
    monkeypatch.setattr(queue, "score_run", score)


def test_split_cpu_budget_by_independent_run_and_serialize_symlinks(tmp_path, monkeypatch):
    submit(tmp_path, "a", priority=1)
    (tmp_path / "alias").symlink_to(tmp_path / "a")
    submit(tmp_path, "alias", priority=2, stage="quick")
    submit(tmp_path, "b", priority=3)
    ready = threading.Barrier(2)
    done = threading.Event()
    observed = {}

    def score(args):
        assert args.batch == 96 and args.verify_cached and args.resume
        name = args.run.name
        observed[name] = args.workers
        if name == "alias":
            assert done.is_set()
        else:
            ready.wait(timeout=3)
            if name == "a":
                done.set()
        return {"scored": 1}

    parallel(monkeypatch, score)
    result = drain(tmp_path, monkeypatch, "--parallel-jobs", 2, "--workers", 5)
    assert result["counts"] == {"done": 3}
    assert observed["a"] == 3 and observed["b"] == 2 and 1 <= observed["alias"] <= 5


def test_limits_and_failures_remain_per_job_and_the_worker_budget_is_shared(tmp_path, monkeypatch):
    for i in range(5):
        submit(tmp_path, str(i), priority=i)

    def score(args):
        assert 1 <= args.workers <= 2
        if args.run.name == "0":
            raise ValueError("Invalid exported actor")
        return {"scored": 1}

    parallel(monkeypatch, score, 6144)
    options = ["--parallel-jobs", 5, "--reserve-mib", 4096, "--worker-mib", 1024, "--workers", 6]
    result = drain(tmp_path, monkeypatch, *options, "--limit", 3)
    assert result["counts"] == {"done": 2, "failed": 1, "queued": 2}
    assert [j["workers"] for j in result["jobs"][:2]] == [1, 1]
    assert sum(x["attempts"] for x in result["jobs"]) == 3
    result = drain(tmp_path, monkeypatch, *options)
    assert result["counts"] == {"done": 4, "failed": 1}
    assert "Invalid exported actor" in result["jobs"][0]["error"]


def test_parallel_admission_stops_on_memory_pressure(tmp_path, monkeypatch):
    for name in ("a", "b"):
        submit(tmp_path, name)

    parallel(monkeypatch, lambda args: pytest.fail("No memory available"), 300)
    result = drain(tmp_path, monkeypatch, "--parallel-jobs", 3, "--workers", 3)
    assert result["counts"] == {"blocked": 1, "queued": 1}
    assert not any(j["attempts"] for j in result["jobs"])


def test_shared_host_limit_blocks_before_parallel_pool_creation(tmp_path, monkeypatch):
    from mimicplayground import replay_parallel

    for name in ("a", "b"):
        submit(tmp_path, name)
    parallel(monkeypatch, lambda args: pytest.fail("Memory limit reached"))
    monkeypatch.setattr(replay_parallel, "_executor", lambda *a: pytest.fail("No pool while blocked"))
    monkeypatch.setattr(queue, "_cgroups", lambda: iter([tmp_path]))
    (tmp_path / "memory.pressure").write_text("full avg60=2.00\n")
    result = drain(tmp_path, monkeypatch, "--parallel-jobs", 2, "--workers", 4, "--pause-on-full-psi")
    assert result["counts"] == {"blocked": 1, "queued": 1}


def test_parallel_admission_preserves_the_minimum_for_each_replay(tmp_path, monkeypatch):
    for i in range(5):
        submit(tmp_path, str(i), priority=i)
    parallel(monkeypatch, lambda args: {"scored": 1})
    result = drain(tmp_path, monkeypatch, "--parallel-jobs", 5, "--workers", 7, "--min-workers", 3)
    assert result["counts"] == {"done": 5}
    assert [j["workers"] for j in result["jobs"][:2]] == [4, 3]
    assert all(3 <= j["workers"] <= 7 for j in result["jobs"])


@pytest.mark.parametrize("minimum", [1, 2])
def test_latency_waits_for_prior_replays_and_uses_its_own_core(tmp_path, monkeypatch, minimum):
    for i, stage in enumerate(("dev", "latency", "dev")):
        submit(tmp_path, str(i), priority=i, stage=stage)
    order = []
    cpu = min(os.sched_getaffinity(0))

    def score(args):
        order.append(args.stage)
        if args.stage == "latency":
            assert args.workers == 1 and os.sched_getaffinity(0) == {cpu}
        return {"scored": 1}

    parallel(monkeypatch, score)
    result = drain(
        tmp_path,
        monkeypatch,
        "--parallel-jobs",
        2,
        "--workers",
        4,
        "--latency-cpu",
        cpu,
        "--min-workers",
        minimum,
    )
    assert result["counts"] == {"done": 3}
    assert order == ["dev", "latency", "dev"]


def test_spawn_ready_and_failed_records_are_isolated(tmp_path, monkeypatch):
    submit(tmp_path, "a", state="validating")
    submit(tmp_path, "b", state="failed")
    result = drain(
        tmp_path,
        monkeypatch,
        "--parallel-jobs",
        2,
        "--workers",
        2,
        "--cache-selections",
        "--reserve-cpus",
        0,
        "--worker-mib",
        64,
        "--reserve-mib",
        64,
    )
    assert result["counts"] == {"waiting": 1, "failed": 1}
    with pytest.raises(ValueError, match="parallel"):
        drain(tmp_path, monkeypatch, "--parallel-jobs", 0)


def test_spawned_job_keeps_dispatcher_lock_after_parent_drops_its_copy(tmp_path):
    from mimicplayground.replay_parallel import _executor

    with queue._lock(tmp_path) as fd:
        pool = _executor(1, fd)
        assert pool.submit(os.getpid).result(timeout=15) != os.getpid()
    with pool, pytest.raises(BlockingIOError), queue._lock(tmp_path):
        pytest.fail("Unprotected orphan job")
    with queue._lock(tmp_path):
        pass


def test_parallel_jobs_respect_the_shared_pool_budget(tmp_path, monkeypatch):
    for i in range(4):
        submit(tmp_path, str(i), priority=i)
    parallel(monkeypatch, lambda args: {"scored": 1})
    result = drain(
        tmp_path,
        monkeypatch,
        "--parallel-jobs",
        4,
        "--workers",
        8,
        "--pool",
        tmp_path / "pool",
        "--pool-cpus",
        5,
        "--pool-mib",
        4000,
        "--worker-mib",
        2000,
    )
    assert result["counts"] == {"done": 4}
    assert result["jobs"][0]["workers"] == 1
    for job in result["jobs"]:
        grant = job["resources"]["pool"]
        assert grant["previous_mib"] + grant["reserved_mib"] <= 4000


def test_baseline_readers_wait_for_a_writer_but_can_share_a_source(tmp_path):
    from mimicplayground.replay_parallel import _conflict, _paths

    a = _paths({"run": tmp_path / "a"})
    b = _paths({"run": tmp_path / "b", "failures_from": tmp_path / "a" / "eval" / "final"})
    c = _paths({"run": tmp_path / "c", "failures_from": tmp_path / "a"})
    assert _conflict(a, b) and _conflict(c, a) and not _conflict(b, c)


def test_partial_refill_never_uses_zero_as_a_worker_limit(tmp_path, monkeypatch):
    # Two distinct runs split three cores. Two more runs arrive when just
    # the smaller allocation is free. Zero would mean "all workers".
    submit(tmp_path, "big", priority=1)
    submit(tmp_path, "small", priority=2)
    refill = threading.Event()
    seen = {}

    def score(args):
        name = args.run.name
        seen[name] = args.workers
        if name == "big":
            assert refill.wait(5)
        if name == "small":
            submit(tmp_path, "next")
            submit(tmp_path, "last")
        if name == "next":
            refill.set()
        return {"scored": 1}

    parallel(monkeypatch, score)
    out = drain(tmp_path, monkeypatch, "--parallel-jobs", 3, "--workers", 3)
    assert out["counts"] == {"done": 4}
    assert seen["big"] == 2 and seen["small"] == seen["next"] == 1
    assert 1 <= seen["last"] <= 3


def test_blocked_job_stops_new_admissions_without_losing_active_results(tmp_path, monkeypatch):
    for i in range(4):
        submit(tmp_path, str(i), priority=i)
    entered = threading.Barrier(2)

    def score(args):
        entered.wait(timeout=3)
        if args.run.name == "0":
            raise queue.MemoryPressure("below reserve")
        return {"scored": 1}

    parallel(monkeypatch, score)
    # Hold the successful result until after the dispatcher observes blockage.
    from mimicplayground import replay_parallel

    wait = replay_parallel.wait
    handled = threading.Event()
    run = replay_parallel._run

    def observe(*args, **options):
        completed = wait(*args, **options)
        handled.set()
        return completed

    def finish(item, options):
        blocked = run(item, options)
        if not blocked:
            assert handled.wait(5)
        return blocked

    monkeypatch.setattr(replay_parallel, "wait", observe)
    monkeypatch.setattr(replay_parallel, "_run", finish)
    opts = ["--parallel-jobs", 2, "--workers", 4]
    out = drain(tmp_path, monkeypatch, *opts)
    assert out["counts"] == {"done": 1, "blocked": 1, "queued": 2}
    parallel(monkeypatch, lambda args: {"scored": 1})
    out = drain(tmp_path, monkeypatch, *opts)
    assert out["counts"] == {"done": 4}
    assert [j["attempts"] for j in out["jobs"]] == [2, 1, 1, 1]
