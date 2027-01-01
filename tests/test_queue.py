import json
import os
import sys

import pytest

from mimicplayground import cli
from mimicplayground.evaluate import save


def test_dispatcher_reuses_only_unchanged_verified_inputs(tmp_path, monkeypatch):
    from mimicplayground import replay_queue as q

    calls = []

    def read(store, split, raw):
        calls.append((store, split, raw))
        return {"split": split}, [(0, 0, 10, None), (1, 10, 20, None)]

    monkeypatch.setattr(q, "selection", read)
    store = tmp_path / "store"
    store.mkdir()
    for name in ("library.json", "states.npy", "evaluation.npz"):
        (store / name).write_bytes(b"v1")
    cached = q.verified_selections()
    identity, rows = cached(store, "dev", False)
    rows.reverse()
    identity["split"] = "other"
    assert cached(store, "dev", False) == ({"split": "dev"}, [(0, 0, 10, None), (1, 10, 20, None)])
    assert len(calls) == 1
    cached(store, "quick", False)
    assert len(calls) == 2
    for i, file in enumerate(q.SELECTION_FILES):
        path = store / file
        path.parent.mkdir(exist_ok=True)
        tmp = path.with_suffix(".new")
        tmp.write_bytes(b"v2")
        if path.is_file():
            st = path.stat()
            os.utime(tmp, ns=(st.st_atime_ns, st.st_mtime_ns))
        tmp.replace(path)
        cached(store, "dev", False)
        cached(store, "dev", False)
        assert len(calls) == 3 + i
    q.verified_selections()(store, "dev", False)
    assert len(calls) == 3 + len(q.SELECTION_FILES)


def test_dispatcher_rejects_a_store_changed_during_the_initial_scan(tmp_path, monkeypatch):
    from mimicplayground import replay_queue as q

    def read(store, split, raw):
        (store / "states.npy").write_bytes(b"modified")
        return {}, []

    monkeypatch.setattr(q, "selection", read)
    with pytest.raises(ValueError, match="changed"):
        q.verified_selections()(tmp_path, "dev", False)


def test_transient_memory_pressure_pauses_admission_with_a_finite_timeout(monkeypatch):
    from mimicplayground import replay_queue as q

    t, free = [0.0], [100, 300, 8192]
    monkeypatch.setattr(q.time, "monotonic", lambda: t[0])
    monkeypatch.setattr(q.time, "sleep", lambda s: t.__setitem__(0, t[0] + s))
    monkeypatch.setattr(q, "limits", lambda: {"available_mib": free.pop(0) if free else 128})
    assert q.await_memory(2048, 5)["available_mib"] == 8192
    assert 0 < t[0] <= 5
    start = t[0]
    with pytest.raises(q.MemoryPressure):
        q.await_memory(2048, 0)
    assert t[0] == start
    with pytest.raises(q.MemoryPressure):
        q.await_memory(2048, 2.5)
    assert t[0] == start + 2.5
    for allowance in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            q.await_memory(2048, allowance)


def mplay(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["mplay", "queue", *map(str, args)])
    cli.main()
    return json.loads(capsys.readouterr().out)


def test_conditional_jobs_keep_distinct_identities_and_do_not_skip_required_stages(
    tmp_path, monkeypatch, capsys
):
    run, queue = tmp_path / "run", tmp_path / "queue"
    run.mkdir()
    save(run / "run.json", {"status": "running"})
    args = ("add", queue, run, "--store", tmp_path, "--python", sys.executable)

    def submit(*extra):
        return mplay(monkeypatch, capsys, *args, *extra)

    base = submit("--stage", "quick", "--select", "all")
    job = submit("--stage", "quick", "--unresolved", "100")
    assert job["job"]["select"] == ["all"] and job["job"]["unresolved"] == "100"
    assert base["id"] != job["id"]
    assert submit("--stage", "quick", "--unresolved", "100")["id"] == job["id"]
    for stage in ("final", "latency"):
        with pytest.raises(ValueError, match="unresolved"):
            submit("--stage", stage, "--unresolved", "100")
    with pytest.raises(SystemExit):
        submit("--stage", "nominal", "--unresolved", "98")


def test_next_nominal_freezes_one_save_and_skips_it_if_new_evidence_arrives(tmp_path, monkeypatch, capsys):
    from mimicplayground import boards, replay_queue

    run, queue = tmp_path / "run", tmp_path / "queue"
    run.mkdir()
    save(run / "run.json", {"status": "completed", "scope": "bones129k"})
    files = ["ckpt_2.npz", "ckpt_10.npz"]
    save(run / "checkpoints.json", [{"file": name} for name in files])
    candidates = files.copy()

    def pending(root, threshold):
        assert root == run and threshold == "99.99"
        return candidates.copy(), 12

    monkeypatch.setattr(boards, "unresolved", pending)
    args = ("add", queue, run, "--store", tmp_path, "--python", sys.executable)

    def submit(name="next"):
        return mplay(
            monkeypatch, capsys, *args, "--stage", "nominal", "--unresolved", "99.99", "--select", name
        )

    job = submit()
    assert job["job"]["select"] == [files[0]]
    assert job == submit() == submit(files[0])
    candidates.pop(0)
    # A queued job never consumes the next candidate in place of a disqualified one.
    assert replay_queue.score_run(replay_queue._args(job))["scored"] == 0
    new = submit()
    assert new["job"]["select"] == [files[1]] and new["id"] != job["id"]
    candidates.clear()
    assert submit() == {"state": "skipped", "reason": "no_unresolved_checkpoint", "unresolved": "99.99"}
    assert replay_queue.status(queue)["counts"] == {"queued": 2}


@pytest.mark.parametrize(
    "extra",
    [
        ("--stage", "nominal", "--select", "next"),
        ("--stage", "quick", "--unresolved", "100", "--select", "next"),
        ("--stage", "nominal", "--unresolved", "100", "--select", "next", "last"),
    ],
)
def test_next_requires_a_single_nominal_target(tmp_path, monkeypatch, capsys, extra):
    save(tmp_path / "run.json", {"status": "completed"})
    args = ("add", tmp_path / "q", tmp_path, "--store", tmp_path, "--python", sys.executable)
    with pytest.raises(ValueError, match="--select next"):
        mplay(monkeypatch, capsys, *args, *extra)
    assert not (tmp_path / "q").exists()


@pytest.mark.parametrize(
    "extra",
    [
        ["--stage", "nominal", "--gates", "FILE"],
        ["--stage", "quality"],
        ["--stage", "quality", "--gates", "FILE", "--select", "last"],
        ["--stage", "quality", "--gates", "FILE", "--unresolved", "100"],
        ["--stage", "quality", "--gates", "FILE", "--reuse-nominal"],
        ["--stage", "quality", "--gates", "FILE", "--failures-from", "FILE"],
        ["--stage", "quality", "--gates", "FILE", "--smoke"],
    ],
)
def test_quality_plans_are_specific_to_one_non_synthetic_checkpoint(tmp_path, monkeypatch, capsys, extra):
    limits = tmp_path / "gate.json"
    save(limits, {"mpjpe_mm": 20})
    save(tmp_path / "run.json", {"status": "completed"})
    args = ["add", tmp_path / "q", tmp_path, "--python", sys.executable]
    if "--smoke" not in extra:
        args.extend(("--store", tmp_path))
    with pytest.raises(ValueError, match="quality"):
        mplay(monkeypatch, capsys, *args, *(limits if s == "FILE" else s for s in extra))
    assert not (tmp_path / "q").exists()


def test_limits_account_for_quota_affinity_and_reclaimable_pages(tmp_path):
    from mimicplayground.replay_queue import MemoryPressure, capacity, limits

    (tmp_path / "cpu.max").write_text("4800000 100000")
    (tmp_path / "memory.max").write_text(str(503 << 30))
    (tmp_path / "memory.current").write_text(str(502 << 30))
    (tmp_path / "memory.stat").write_text(f"anon {80 << 30}\ninactive_file {78 << 30}\n")
    free = limits(tmp_path, host_mib=100000, affinity=96)
    assert free["cpus"] == 48 and free["available_mib"] == 79 * 1024
    assert capacity(free, workers=0, reserve_cpus=16, reserve_mib=16384, worker_mib=1536) == 32
    free = limits(tmp_path, host_mib=10000, affinity=16)
    assert free["cpus"] == 16 and free["available_mib"] == 10000
    assert capacity(free, workers=12, reserve_cpus=2, reserve_mib=4096, worker_mib=1024) == 5
    with pytest.raises(MemoryPressure):
        capacity(free, workers=12, reserve_cpus=2, reserve_mib=10240, worker_mib=1024)


@pytest.mark.parametrize("pending_status", ["ready", "running", "validating"])
def test_queue_prioritizes_ready_runs_and_retries_without_duplicates(
    tmp_path, monkeypatch, capsys, pending_status
):
    from mimicplayground import replay_queue as q

    spool = tmp_path / "spool"

    def call(*args):
        return mplay(monkeypatch, capsys, *args)

    def enqueue(name, priority, phase):
        root = tmp_path / name
        root.mkdir(exist_ok=True)
        save(root / "run.json", {"status": phase})
        return call("add", spool, root, "--smoke", "--python", sys.executable, "--priority", priority)

    a = enqueue("low", 50, "completed")
    assert a["id"] == enqueue("low", 50, "completed")["id"]
    enqueue("urgent", 1, "completed")
    enqueue("later", 0, pending_status)
    calls = []

    def score(args):
        assert args.resume and args.workers == 2
        calls.append(args.run.name)
        if len(calls) == 1:
            raise InterruptedError("interrupted")
        return {"scored": 1}

    monkeypatch.setattr(q, "score_run", score)
    monkeypatch.setattr(q, "limits", lambda: {"cpus": 32, "available_mib": 65536})
    result = call("run", spool, "--workers", 2)
    assert calls == ["urgent", "low"]
    assert result["counts"] == {"failed": 1, "done": 1, "waiting": 1}
    save(tmp_path / "later/run.json", {"status": "completed"})
    call("run", spool, "--workers", 2, "--retry")
    assert calls == ["urgent", "low", "later", "urgent"]
    assert call("status", spool)["counts"] == {"done": 3}
    call("run", spool, "--workers", 2)
    assert len(calls) == 4


def test_queue_shares_worker_and_memory_budgets_and_retries_busy_jobs(tmp_path, monkeypatch, capsys):
    from mimicplayground import replay_pool, replay_queue

    run, directory = tmp_path / "run", tmp_path / "jobs"
    run.mkdir()
    save(run / "run.json", {"status": "completed"})
    monkeypatch.setattr(replay_queue, "limits", lambda: {"cpus": 48, "available_mib": 60000})

    def score(args):
        assert args.workers == 2
        with (
            pytest.raises(replay_pool.Busy),
            replay_pool.claim(directory, 6, 8000, workers=1, worker_mib=800),
        ):
            pass
        return {"scored": 1}

    monkeypatch.setattr(replay_queue, "score_run", score)
    mplay(monkeypatch, capsys, "add", directory, run, "--smoke", "--python", sys.executable)
    args = (
        "run",
        directory,
        "--pool",
        directory,
        "--pool-cpus",
        6,
        "--pool-mib",
        8000,
        "--worker-mib",
        2000,
        "--workers",
        8,
    )
    with replay_pool.claim(directory, 6, 8000, workers=6, worker_mib=1000):
        result = mplay(monkeypatch, capsys, *args)
        assert result["counts"] == {"blocked": 1}
        assert result["jobs"][0]["attempts"] == 0
    with replay_pool.claim(directory, 6, 8000, workers=2, worker_mib=2000):
        result = mplay(monkeypatch, capsys, *args)
        assert result["counts"] == {"done": 1}
        grant = result["jobs"][0]["resources"]["pool"]
        assert grant["workers"] == 2 and grant["previous_mib"] == 4000


@pytest.mark.parametrize("options", [("--pool-cpus", 5), ("--pool", "x"), ("--pool-mib", 0)])
def test_incomplete_pool_options_fail_before_dispatch(tmp_path, monkeypatch, capsys, options):
    with pytest.raises(ValueError, match="pool"):
        mplay(monkeypatch, capsys, "run", tmp_path, *options)


def test_latency_pins_and_restores_cpu(tmp_path, monkeypatch, capsys):
    from mimicplayground import replay_queue as q

    spool = tmp_path / "spool"
    run = tmp_path / "run"
    run.mkdir()
    save(run / "run.json", {"status": "completed"})
    cpus = os.sched_getaffinity(0)
    cpu = min(cpus)
    mplay(
        monkeypatch,
        capsys,
        "add",
        spool,
        run,
        "--store",
        tmp_path,
        "--stage",
        "latency",
        "--python",
        sys.executable,
    )
    seen = []

    def score(args):
        seen.append((os.sched_getaffinity(0), args.resume, args.workers))
        return {"scored": 1}

    monkeypatch.setattr(q, "score_run", score)
    monkeypatch.setattr(q, "limits", lambda: {"cpus": 32, "available_mib": 65536})
    result = mplay(monkeypatch, capsys, "run", spool, "--latency-cpu", cpu)
    assert result["counts"] == {"done": 1} and seen == [({cpu}, False, 1)]
    assert os.sched_getaffinity(0) == cpus


def test_a_pinned_pool_does_not_reserve_the_same_cores_twice(tmp_path):
    from mimicplayground.replay_queue import capacity, limits

    (tmp_path / "cpu.max").write_text("4800000 100000")
    free = limits(tmp_path, host_mib=100000, affinity=3)
    assert capacity(free, workers=3, reserve_cpus=16, reserve_mib=16384, worker_mib=2048) == 3


def test_clean_active_cache_has_limited_credit_only_on_unstalled_hosts(tmp_path):
    from mimicplayground.replay_queue import limits

    (tmp_path / "memory.max").write_text(str(503 << 30))
    (tmp_path / "memory.current").write_text(str(501 << 30))
    stats = {
        "inactive_file": 8,
        "active_file": 400,
        "file": 409,
        "file_mapped": 70,
        "shmem": 1,
        "file_dirty": 9,
        "file_writeback": 1,
    }

    def write():
        (tmp_path / "memory.stat").write_text("".join(f"{k} {n << 30}\n" for k, n in stats.items()))

    def mib():
        return limits(tmp_path, host_mib=100000, affinity=32)["available_mib"]

    write()
    assert mib() == 10 * 1024
    psi = tmp_path / "memory.pressure"
    psi.write_text("some avg10=0.00 avg60=0.02 avg300=0.02 total=123\nfull avg10=0.00 avg60=0.00\n")
    assert mib() == 50 * 1024
    psi.write_text("some avg10=0.91 avg60=0.02 avg300=0.02 total=123\nfull avg10=0.33 avg60=0.00\n")
    assert mib() == 10 * 1024
    stats["file_mapped"] = 397
    write()
    assert mib() == 3 * 1024


def test_opt_in_memory_limits_cover_live_workers_and_preserve_the_file_cache(tmp_path, monkeypatch, capsys):
    from mimicplayground import replay_queue as q

    spool = tmp_path / "queue"
    save(tmp_path / "run.json", {"status": "completed"})
    mplay(monkeypatch, capsys, "add", spool, tmp_path, "--smoke", "--python", sys.executable)
    monkeypatch.setattr(q, "_cgroups", lambda: iter([tmp_path]))
    monkeypatch.setattr(q, "limits", lambda: {"cpus": 48, "available_mib": 64000})
    stat = tmp_path / "memory.stat"
    pressure = tmp_path / "memory.pressure"

    def write(mib):
        stat.write_text(f"anon {mib << 20}\nshmem {1 << 30}\nslab {2 << 30}\nfile {300 << 30}\n")

    pressure.write_text("full avg10=0.00 avg60=0.00 avg300=0.00 total=1\n")
    options = (
        "run",
        spool,
        "--workers",
        8,
        "--reserve-mib",
        0,
        "--worker-mib",
        1024,
        "--max-anon-shmem-slab-mib",
        10 * 1024,
        "--pause-on-full-psi",
    )
    write(7 * 1024)
    monkeypatch.setattr(q, "score_run", lambda a: pytest.fail("cannot start at the ceiling"))
    blocked = mplay(monkeypatch, capsys, *options)["jobs"][0]
    assert blocked["state"] == "blocked" and blocked["attempts"] == 0
    assert "anon" in blocked["error"]
    write(5 * 1024)

    def pressure_after_admission(args):
        assert args.workers == 2
        pressure.write_text("some avg60=0.00\nfull avg10=0.00 avg60=0.01 avg300=0.00 total=1\n")
        args.guard()
        pytest.fail("full PSI should pause a running job even with zero reserve")

    monkeypatch.setattr(q, "score_run", pressure_after_admission)
    blocked = mplay(monkeypatch, capsys, *options)["jobs"][0]
    assert blocked["state"] == "blocked" and "avg60" in blocked["error"]
    pressure.write_text("full avg10=0.00 avg60=0.00 avg300=0.00 total=2\n")
    monkeypatch.setattr(q, "score_run", lambda a: a.guard() or {"scored": 1})
    assert mplay(monkeypatch, capsys, *options)["counts"] == {"done": 1}


@pytest.mark.parametrize("invalid", ["", "some avg60=0.00", "full avg60=nan", "full avg60=-0.1"])
def test_requested_memory_guard_requires_valid_readings(tmp_path, monkeypatch, invalid):
    from types import SimpleNamespace

    from mimicplayground import replay_queue as q

    monkeypatch.setattr(q, "_cgroups", lambda: iter([tmp_path]))
    monkeypatch.setattr(q, "limits", lambda: {"cpus": 48, "available_mib": 64000})
    (tmp_path / "memory.pressure").write_text(invalid)
    with pytest.raises(q.MemoryPressure):
        q.await_memory(1, 0, options=SimpleNamespace(pause_on_full_psi=True))
    (tmp_path / "memory.stat").write_text("anon 5\nslab 50\n")
    with pytest.raises(q.MemoryPressure):
        q.await_memory(1, 0, options=SimpleNamespace(max_anon_shmem_slab_mib=350 * 1024))


def test_optional_pressure_guard_waits_for_recovery(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from mimicplayground import replay_queue as q

    monkeypatch.setattr(q, "_cgroups", lambda: iter([tmp_path]))
    monkeypatch.setattr(q, "limits", lambda: {"cpus": 48, "available_mib": 64000})
    psi = tmp_path / "memory.pressure"
    psi.write_text("full avg60=0.01")
    monkeypatch.setattr(q.time, "sleep", lambda s: psi.write_text("full avg60=0.00"))
    assert q.await_memory(100, 5, options=SimpleNamespace(pause_on_full_psi=True))["available_mib"] == 64000


def test_memory_pressure_blocks_before_the_next_batch_and_allows_retry(tmp_path, monkeypatch, capsys):
    from mimicplayground import replay_queue as q

    run, spool = tmp_path / "run", tmp_path / "spool"
    run.mkdir()
    save(run / "run.json", {"status": "completed"})
    mplay(monkeypatch, capsys, "add", spool, run, "--smoke", "--python", sys.executable)
    available = iter([64000, 3000, 64000, 64000])
    monkeypatch.setattr(q, "limits", lambda: {"cpus": 32, "available_mib": next(available)})
    monkeypatch.setattr(q, "score_run", lambda a: a.guard() or {"scored": 1})
    assert mplay(monkeypatch, capsys, "run", spool)["counts"] == {"blocked": 1}
    assert mplay(monkeypatch, capsys, "run", spool)["counts"] == {"done": 1}


def test_large_replay_waits_for_a_useful_worker_count_before_starting(tmp_path, monkeypatch, capsys):
    from mimicplayground import replay_queue as q

    run, spool = tmp_path / "run", tmp_path / "spool"
    run.mkdir()
    save(run / "run.json", {"status": "completed"})
    mplay(monkeypatch, capsys, "add", spool, run, "--smoke", "--python", sys.executable)
    # A single worker fits immediately. Three fit only after the second poll.
    free = iter([5120, 6144, 7168, 4096])
    monkeypatch.setattr(q, "limits", lambda: {"cpus": 8, "available_mib": next(free)})
    pauses = []
    monkeypatch.setattr(q.time, "sleep", pauses.append)
    monkeypatch.setattr(q, "score_run", lambda a: a.guard() or {"scored": 1})
    result = mplay(
        monkeypatch,
        capsys,
        "run",
        spool,
        "--workers",
        5,
        "--min-workers",
        3,
        "--worker-mib",
        1024,
        "--memory-wait-seconds",
        10,
    )
    assert pauses == [1, 1]
    assert result["counts"] == {"done": 1}
    assert result["jobs"][0]["workers"] == 3


def test_replica_collision_allows_unrelated_replay_to_start(tmp_path, monkeypatch, capsys):
    from mimicplayground import replay_pool
    from mimicplayground import replay_queue as q

    spool, pool = tmp_path / "queue", tmp_path / "pool"
    for priority, name in enumerate(("duplicate", "independent"), 1):
        run = tmp_path / name
        run.mkdir()
        save(run / "run.json", {"status": "completed"})
        mplay(
            monkeypatch,
            capsys,
            "add",
            spool,
            run,
            "--python",
            sys.executable,
            "--store",
            tmp_path,
            "--stage",
            "nominal",
            "--priority",
            priority,
        )
    monkeypatch.setattr(q, "limits", lambda: {"cpus": 4, "quota_cpus": 48, "available_mib": 65536})
    calls = []

    def score(args):
        assert args.replay_pool == pool
        with replay_pool.unique_replay(pool, {"actor": args.run.name}, ("nominal",)):
            calls.append(args.run.name)
            return {"scored": 1}

    monkeypatch.setattr(q, "score_run", score)
    options = ["run", spool, "--pool", pool, "--pool-cpus", 8, "--pool-mib", 16384]
    with replay_pool.unique_replay(pool, {"actor": "duplicate"}, ("nominal",)):
        result = mplay(monkeypatch, capsys, *options)
        assert result["counts"] == {"blocked": 1, "done": 1}
        assert calls == ["independent"]
    assert mplay(monkeypatch, capsys, *options)["counts"] == {"done": 2}
    assert calls == ["independent", "duplicate"]


def test_worker_minimum_applies_after_cpu_and_pool_limits(tmp_path, monkeypatch, capsys):
    from mimicplayground import replay_pool
    from mimicplayground import replay_queue as q

    run, spool = tmp_path / "run", tmp_path / "spool"
    run.mkdir()
    save(run / "run.json", {"status": "completed"})
    mplay(monkeypatch, capsys, "add", spool, run, "--smoke", "--python", sys.executable)
    resources = {"cpus": 2, "quota_cpus": 48, "available_mib": 65536}
    monkeypatch.setattr(q, "limits", lambda: resources)
    calls = []
    monkeypatch.setattr(q, "score_run", lambda a: calls.append(a.workers) or {"scored": 1})
    options = ["run", spool, "--pool", tmp_path, "--pool-cpus", 6, "--pool-mib", 16384]

    def dispatch():
        return mplay(monkeypatch, capsys, *options, "--min-workers", 4)["jobs"][0]

    blocked = dispatch()
    assert blocked["state"] == "blocked" and blocked["attempts"] == 0
    resources["cpus"] = 8
    with replay_pool.claim(tmp_path, 6, 16384, workers=3, worker_mib=1536):
        busy = dispatch()
        assert busy["state"] == "blocked" and busy["attempts"] == 0
        assert calls == []
    assert dispatch()["state"] == "done" and calls == [6]
    for n in (0, -1, 4):
        with pytest.raises(ValueError, match="min-workers"):
            mplay(monkeypatch, capsys, *options, "--workers", 3, "--min-workers", n)
    with pytest.raises(ValueError, match="pool"):
        mplay(monkeypatch, capsys, *options, "--min-workers", 5, "--worker-mib", 4096)
    with pytest.raises(ValueError, match="worker-mib"):
        mplay(monkeypatch, capsys, *options, "--worker-mib", 0)


def test_training_lock_pauses_then_resumes_a_drain(tmp_path, monkeypatch, capsys):
    import fcntl

    from mimicplayground import replay_queue as q

    run, spool = tmp_path / "run", tmp_path / "spool"
    run.mkdir()
    save(run / "run.json", {"status": "completed"})
    mplay(monkeypatch, capsys, "add", spool, run, "--smoke", "--python", sys.executable)
    monkeypatch.setattr(q, "limits", lambda: {"cpus": 8, "quota_cpus": 8, "available_mib": 65536})
    lock = tmp_path / "training.lock"
    calls = []

    def fake(a):
        calls.append(1)
        if len(calls) == 1:
            with lock.open("r") as other:
                fcntl.flock(other, fcntl.LOCK_EX)
                a.guard()
        return {"scored": 1}

    monkeypatch.setattr(q, "score_run", fake)

    def drain():
        return mplay(monkeypatch, capsys, "run", spool, "--workers", 1, "--yield-to-training", lock)["jobs"][
            0
        ]

    with lock.open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        assert drain()["state"] == "blocked" and not calls
        from mimicplayground import replay_parallel

        monkeypatch.setattr(replay_parallel, "_executor", lambda *a: pytest.fail("spawned while training"))
        parallel = mplay(
            monkeypatch,
            capsys,
            "run",
            spool,
            "--workers",
            2,
            "--parallel-jobs",
            2,
            "--yield-to-training",
            lock,
        )
        assert parallel["jobs"][0]["state"] == "blocked" and not calls
    assert drain()["state"] == "blocked" and len(calls) == 1
    assert drain()["state"] == "done" and len(calls) == 2
