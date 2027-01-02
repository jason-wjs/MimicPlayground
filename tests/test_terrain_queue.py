import os
from contextlib import nullcontext
from functools import lru_cache
from types import SimpleNamespace

import pytest

from mimicplayground.terrain import queue
from mimicplayground.terrain.scenes import digest


def entry(name="xmimic", seed=1):
    return {
        "method": name,
        "seed": seed,
        "training": ["v1"],
        "interface": "standard",
        "policy_sha256": digest([name, seed]),
        "final_policy_sha256": digest([name, seed]),
        "budget_s": 1800,
        "cutoff_s": 1800,
        "recipe": "budget30",
        "seconds": 1790.0,
    }


def test_cohort_is_frozen_before_replay_and_rejects_relabelled_exports(tmp_path):
    rows = [entry(), entry(seed=2)]
    cohort = queue.enroll(tmp_path, "manifest", rows)
    assert queue.enroll(tmp_path, "manifest", rows) == cohort
    assert queue.read_cohort(tmp_path, "manifest") == cohort
    with pytest.raises(ValueError):
        queue.validate([entry(), dict(entry(seed=2), cutoff_s=1200, seconds=1199)])
    with pytest.raises(ValueError):
        queue.validate([entry(), entry(seed=0)])
    with pytest.raises(ValueError, match="cohort"):
        queue.enroll(tmp_path, "manifest", rows[:1])
    with pytest.raises(ValueError, match="cohort"):
        queue.read_cohort(tmp_path, "other")
    for bad in [
        entry(),
        dict(entry(seed=2), training=["v2"]),
        dict(entry(seed=2), interface="pose"),
        dict(entry("mimicnow"), policy_sha256=rows[0]["policy_sha256"]),
        dict(entry(seed=2), seconds=1801),
    ]:
        with pytest.raises(ValueError):
            queue.validate([rows[0], bad])


def test_cpu_or_disk_shortage_prevents_launch_and_releases_claims(tmp_path, monkeypatch):
    opts = SimpleNamespace(
        pool=tmp_path, workers=2, pool_cpus=2, pool_mib=8192, floor_mib=4096, out=tmp_path, bundle=tmp_path
    )
    monkeypatch.setattr(queue.replay_queue, "limits", lambda: {"cpus": 8, "available_mib": 10240})
    monkeypatch.setattr(queue.disk_pool, "free_bytes", lambda path: 256 << 20)
    with pytest.raises(OSError, match="disk"), queue.resources(opts, tmp_path, {"id": 1}):
        pytest.fail("unexpected admission")
    assert not queue.disk_pool.active(tmp_path)
    monkeypatch.setattr(queue.disk_pool, "free_bytes", lambda path: 20480 << 20)
    with queue.resources(opts, tmp_path, {"id": 1}) as (n, guard):
        assert n == 2
        assert queue.replay_pool.usage(tmp_path, 2, 8192)["workers"] == 2
        assert queue.replay_pool.usage(tmp_path, 2, 8192)["reserved_mib"] == 2 * queue.WORKER_MIB
        assert len(queue.disk_pool.active(tmp_path)) == 1
        guard()
        monkeypatch.setattr(queue.disk_pool, "free_bytes", lambda path: 1)
        with pytest.raises(OSError):
            guard()
    assert queue.replay_pool.usage(tmp_path, 2, 8192)["workers"] == 0
    assert not queue.disk_pool.active(tmp_path)


def test_host_headroom_cannot_override_cgroup_limits_before_claim(tmp_path, monkeypatch):
    opts = SimpleNamespace(
        pool=tmp_path,
        workers=6,
        pool_cpus=8,
        pool_mib=16384,
        floor_mib=0,
        out=tmp_path,
        bundle=tmp_path,
        max_anon_shmem_slab_mib=9000,
        pause_on_full_psi=True,
    )
    calls = []
    free = {"cpus": 12, "available_mib": queue.RESERVE_MIB + queue.WORKER_MIB}
    monkeypatch.setattr(queue.replay_queue, "limits", lambda: dict(free, available_mib=128 << 10))

    def wait(minimum, seconds, *, options):
        calls.append((minimum, seconds, options))
        if minimum > free["available_mib"]:
            raise queue.replay_queue.MemoryPressure("too low")
        return free

    monkeypatch.setattr(queue.replay_queue, "await_memory", wait)
    with queue.resources(opts, tmp_path, {"id": 1}) as (workers, guard):
        assert workers == 1
        assert calls[0] == (queue.RESERVE_MIB + queue.WORKER_MIB, 15, opts)
        guard()
        assert calls[-1] == (queue.RESERVE_MIB, 15, opts)
    free["available_mib"] -= 1
    with pytest.raises(queue.replay_queue.MemoryPressure), queue.resources(opts, tmp_path, {"id": 2}):
        pytest.fail("unexpected admission")
    assert not queue.disk_pool.active(tmp_path)


def test_admission_requires_a_fresh_checkpoint_in_each_clock_window():
    for cutoff in (600, 1200, 1800):
        row = dict(entry(), cutoff_s=cutoff, seconds=cutoff)
        if cutoff < 1800:
            row["policy_sha256"] = digest(["earlier", cutoff])
        queue.validate([row])
        with pytest.raises(ValueError):
            queue.validate([dict(row, seconds=cutoff - 600)])
    with pytest.raises(ValueError):
        queue.validate(
            [dict(entry(), cutoff_s=1200, seconds=1199, final_policy_sha256=entry()["policy_sha256"])]
        )


@pytest.mark.parametrize("cap", [-1, 0, queue.RESERVE_MIB + queue.WORKER_MIB - 1])
def test_impossible_cgroup_ceiling_fails_before_enrollment_or_retry(monkeypatch, cap):
    opts = SimpleNamespace(bundle=None, xml=None, max_anon_shmem_slab_mib=cap, memory_retry_seconds=1200)
    monkeypatch.setattr(queue.freeze, "load", lambda *_: pytest.fail("invalid ceiling reached enrollment"))
    with pytest.raises(ValueError, match="max-anon-shmem-slab-mib"):
        queue.sweep(opts)


def test_single_worker_releases_local_models_before_wait_and_after_success(tmp_path, monkeypatch):
    opts = SimpleNamespace(out=tmp_path, bundle=tmp_path, xml=None, memory_retry_seconds=90)
    worker = lru_cache(maxsize=1)(object)
    course = lru_cache(maxsize=1)(object)
    monkeypatch.setattr(queue.replay, "_worker", worker)
    monkeypatch.setattr(queue.replay, "_course", course)
    monkeypatch.setattr(queue, "resources", lambda *_: nullcontext((1, None)))
    seen = []

    def run(*args):
        worker()
        course()
        seen.append("run")
        if len(seen) == 1:
            raise queue.replay_queue.MemoryPressure("after first shard")
        return "sealed"

    def wait(*args, **kwargs):
        assert worker.cache_info().currsize == course.cache_info().currsize == 0
        seen.append("wait")

    monkeypatch.setattr(queue.replay, "run", run)
    monkeypatch.setattr(queue.replay_queue, "await_memory", wait)
    spec = {"manifest_sha256": digest("bundle")}
    assert queue.complete(opts, tmp_path, spec, tmp_path / "policy", entry()) == "sealed"
    assert seen == ["run", "wait", "run"]
    assert worker.cache_info().currsize == course.cache_info().currsize == 0


def test_one_memory_retry_waits_outside_all_claims_and_recalculates_capacity(tmp_path, monkeypatch):
    opts = SimpleNamespace(
        pool=tmp_path,
        workers=2,
        pool_cpus=2,
        pool_mib=8192,
        floor_mib=1024,
        out=tmp_path,
        bundle=tmp_path,
        xml=None,
        memory_retry_seconds=90,
    )
    headroom = [10240]
    visits = []

    def ready(minimum, seconds, *, options):
        assert options is opts
        if seconds == 90:
            assert minimum == queue.RESERVE_MIB + queue.WORKER_MIB
            assert queue.replay_pool.usage(tmp_path, 2, 8192)["workers"] == 0
            assert not queue.disk_pool.active(tmp_path)
            visits.append("waiting")
            headroom[0] = minimum
        return {"cpus": 8, "available_mib": headroom[0]}

    def run(*args):
        visits.append(args[-2])
        if len(visits) == 1:
            raise queue.replay_queue.MemoryPressure("host busy")
        return "sealed"

    monkeypatch.setattr(queue.replay_queue, "await_memory", ready)
    monkeypatch.setattr(queue.disk_pool, "free_bytes", lambda path: 20480 << 20)
    monkeypatch.setattr(queue.replay, "run", run)
    spec = {"manifest_sha256": digest("bundle")}
    assert queue.complete(opts, tmp_path, spec, tmp_path / "policy", entry()) == "sealed"
    assert visits == [2, "waiting", 1]


@pytest.mark.parametrize(
    "error, wait, calls",
    [(OSError, 90, 1), (queue.replay_queue.MemoryPressure, 0, 1), (queue.replay_queue.MemoryPressure, 90, 2)],
)
def test_memory_retry_is_opt_in_bounded_and_specific(tmp_path, monkeypatch, error, wait, calls):
    opts = SimpleNamespace(out=tmp_path, bundle=tmp_path, xml=None, memory_retry_seconds=wait)
    attempts = []

    def blocked(*args):
        attempts.append(1)
        raise error("blocked")

    monkeypatch.setattr(queue, "resources", blocked)
    monkeypatch.setattr(queue.replay_queue, "await_memory", lambda *args, **kwargs: None)
    with pytest.raises(error):
        queue.complete(opts, tmp_path, {"manifest_sha256": digest("bundle")}, tmp_path / "policy", entry())
    assert len(attempts) == calls


def test_cache_hint_only_touches_one_owned_regular_trace_and_preserves_bytes(tmp_path, monkeypatch):
    trace = tmp_path / "trace.npy"
    trace.write_bytes(b"sealed trace")
    original = trace.stat()
    hints = []

    def advise(fd, start, length, hint):
        assert os.fstat(fd).st_ino == original.st_ino
        hints.append((start, length, hint))

    monkeypatch.setattr(os, "posix_fadvise", advise, raising=False)
    monkeypatch.setattr(os, "POSIX_FADV_DONTNEED", 4, raising=False)
    assert queue.release_cache(tmp_path)
    assert hints == [(0, 0, 4)]
    assert trace.read_bytes() == b"sealed trace" and trace.stat().st_mtime_ns == original.st_mtime_ns
    link = tmp_path / "other"
    link.hardlink_to(trace)
    assert not queue.release_cache(tmp_path)
    trace.unlink()
    trace.symlink_to(link)
    assert not queue.release_cache(tmp_path)
    assert link.read_bytes() == b"sealed trace" and len(hints) == 1


def test_unsupported_cache_advice_does_not_fail_completed_work(tmp_path, monkeypatch):
    (tmp_path / "trace.npy").write_bytes(b"complete")

    def unsupported(*args):
        raise OSError("unsupported filesystem")

    monkeypatch.setattr(os, "posix_fadvise", unsupported, raising=False)
    assert not queue.release_cache(tmp_path)
    monkeypatch.delattr(os, "posix_fadvise")
    assert not queue.release_cache(tmp_path)


def test_sweep_cache_hint_follows_successful_publication_or_verified_reuse(tmp_path, monkeypatch):
    row = entry()
    receipt = {
        "inputs": {"policy": row},
        "count": 1,
        "steps": 3,
        "resumed": 0,
        "trace_sha256": digest("trace"),
    }
    opts = SimpleNamespace(
        bundle=tmp_path,
        xml=None,
        out=tmp_path / "output",
        pool=tmp_path / "pool",
        runs=[tmp_path],
        cutoff_s=1800,
        seeds=[1],
        release_trace_cache=False,
    )
    dest = opts.out / queue.label(row)
    seen = []
    monkeypatch.setattr(queue.freeze, "load", lambda *_: {"manifest_sha256": digest("bundle")})
    monkeypatch.setattr(queue.replay, "candidate", lambda *_: (tmp_path / "policy", row))
    monkeypatch.setattr(queue, "resources", lambda *_: nullcontext((1, None)))
    monkeypatch.setattr(queue.replay, "parts", lambda *_: 1)
    monkeypatch.setattr(queue.transaction, "finish_published", lambda *_: None)
    monkeypatch.setattr(queue.replay, "audit", lambda *_: (receipt, []))

    def publish(*args):
        dest.mkdir()
        return receipt

    def release(path):
        assert path.is_dir()
        seen.append(path)

    monkeypatch.setattr(queue.replay, "run", publish)
    monkeypatch.setattr(queue, "release_cache", release)
    queue.sweep(opts)
    assert seen == []
    opts.release_trace_cache = True
    queue.sweep(opts)
    assert seen == [dest]
    opts.out = tmp_path / "fresh"
    dest = opts.out / queue.label(row)
    queue.sweep(opts)
    assert seen[-1] == dest and len(seen) == 2
    receipt["inputs"]["policy"] = entry(seed=2)
    with pytest.raises(ValueError, match="another policy"):
        queue.sweep(opts)
    assert len(seen) == 2
