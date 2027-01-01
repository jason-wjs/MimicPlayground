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
