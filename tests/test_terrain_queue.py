from types import SimpleNamespace

import pytest

from mimicplayground.terrain import queue
from mimicplayground.terrain.scenes import digest


def entry(name="xmimic", seed=1):
    return {
        "method": name,
        "seed": seed,
        "training": ["v1"],
        "policy_sha256": digest([name, seed]),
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
        dict(entry("mimicnow"), policy_sha256=rows[0]["policy_sha256"]),
        dict(entry(seed=2), seconds=1801),
    ]:
        with pytest.raises(ValueError):
            queue.validate([rows[0], bad])


def test_cpu_or_disk_shortage_prevents_launch_and_releases_claims(tmp_path, monkeypatch):
    opts = SimpleNamespace(
        pool=tmp_path, workers=2, pool_cpus=2, pool_mib=4096, floor_mib=4096, out=tmp_path, bundle=tmp_path
    )
    monkeypatch.setattr(queue.replay_queue, "limits", lambda: {"cpus": 8, "available_mib": 10240})
    monkeypatch.setattr(queue.disk_pool, "free_bytes", lambda path: 256 << 20)
    with pytest.raises(OSError, match="disk"), queue.resources(opts, tmp_path, {"id": 1}):
        pytest.fail("unexpected admission")
    assert not queue.disk_pool.active(tmp_path)
    monkeypatch.setattr(queue.disk_pool, "free_bytes", lambda path: 20480 << 20)
    with queue.resources(opts, tmp_path, {"id": 1}) as (n, guard):
        assert n == 2
        assert queue.replay_pool.usage(tmp_path, 2, 4096)["workers"] == 2
        assert len(queue.disk_pool.active(tmp_path)) == 1
        guard()
        monkeypatch.setattr(queue.disk_pool, "free_bytes", lambda path: 1)
        with pytest.raises(OSError):
            guard()
    assert queue.replay_pool.usage(tmp_path, 2, 4096)["workers"] == 0
    assert not queue.disk_pool.active(tmp_path)
