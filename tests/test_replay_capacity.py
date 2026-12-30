import json
import sys

import pytest

from mimicplayground import cli, replay_pool, replay_queue


@pytest.fixture
def check(tmp_path, monkeypatch, capsys):
    group = tmp_path / "cgroup"
    group.mkdir()
    (group / "cpu.max").write_text("4800000 100000")
    (group / "cpu.stat").write_text("usage_usec 1000\nnr_throttled 1\n")
    (group / "memory.max").write_text(str(503 << 30))
    (group / "memory.current").write_text(str(400 << 30))
    (group / "memory.stat").write_text(f"anon {100 << 30}\nshmem 0\nslab {8 << 30}\n")
    (group / "memory.pressure").write_text("full avg10=0.00 avg60=0.00 avg300=0.00 total=0\n")
    monkeypatch.setattr(replay_queue, "_cgroups", lambda: iter([group]))
    original = replay_queue.limits
    monkeypatch.setattr(replay_queue, "limits", lambda: original(affinity=16, host_mib=100000))

    def call(*args):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "mplay",
                "queue",
                "capacity",
                "--reserve-cpus",
                "4",
                "--reserve-mib",
                "4096",
                "--worker-mib",
                "1024",
                "--pause-on-full-psi",
                *map(str, args),
            ],
        )
        cli.main()
        text = capsys.readouterr().out
        assert str(tmp_path) not in text
        return json.loads(text)

    return call, group


def test_capacity_uses_the_same_rounded_memory_and_worker_limits(check):
    run, group = check
    assert run()["dispatch_workers"] == 16
    data = run("--max-anon-shmem-slab-mib", 118 * 1024)
    assert data["dispatch_workers"] == 6
    assert data["limits"]["available_mib"] == 10240
    assert run("--workers", 3)["dispatch_workers"] == 3
    assert run("--min-workers", 7, "--max-anon-shmem-slab-mib", 118 * 1024)["dispatch_workers"] == 0
    (group / "memory.stat").write_text(f"anon {100 << 30}\nshmem 1\nslab {8 << 30}\n")
    assert run("--max-anon-shmem-slab-mib", 118 * 1024)["dispatch_workers"] == 5


@pytest.mark.parametrize("text", ["full avg60=0.01", "full avg60=nan", "bad reading"])
def test_capacity_keeps_the_reason_for_an_admission_block(check, text):
    run, group = check
    (group / "memory.pressure").write_text(text)
    data = run()
    assert data["dispatch_workers"] == 0 and data["blocked"]


def test_capacity_observes_live_reservations_without_creating_pool_files(check, tmp_path):
    run, _ = check
    path = tmp_path / "pool"
    flags = ["--pool", path, "--pool-cpus", 8, "--pool-mib", 6500]
    assert run(*flags)["dispatch_workers"] == 6
    assert not path.exists()
    with replay_pool.claim(path, 8, 6500, workers=3, worker_mib=1400):
        before = {p: p.read_bytes() for p in path.rglob("*.slot")}
        data = run(*flags)
        assert data["pool"]["reserved_mib"] == 4200 and data["pool"]["workers"] == 3
        assert data["dispatch_workers"] == 2
        assert run(*flags, "--min-workers", 3)["dispatch_workers"] == 0
        assert before == {p: p.read_bytes() for p in path.rglob("*.slot")}
        with pytest.raises(ValueError, match="agree"):
            run(*flags[:-1], 8192)
    assert run(*flags)["pool"]["workers"] == 0


def test_observed_cpu_demand_limits_new_work_without_double_counting_pool(check, tmp_path, monkeypatch):
    from mimicplayground import replay_capacity

    run, group = check
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "cpu.max").write_text("6400000 100000")
    (parent / "cpu.stat").write_text("usage_usec 2000\n")
    monkeypatch.setattr(replay_capacity.os, "cpu_count", lambda: 192)
    monkeypatch.setattr(replay_queue, "_cgroups", lambda: iter([group, parent]))
    times = iter([1.0, 3.0])
    monkeypatch.setattr(replay_capacity, "monotonic", lambda: next(times))

    def advance(seconds):
        assert seconds == 2
        (group / "cpu.stat").write_text("usage_usec 80401000\nnr_throttled 1\n")
        (parent / "cpu.stat").write_text("usage_usec 117002000\n")

    monkeypatch.setattr(replay_capacity, "sleep", advance)
    pool = tmp_path / "pool"
    with replay_pool.claim(pool, 42, 73728, workers=37, worker_mib=1024):
        data = run("--pool", pool, "--pool-cpus", 42, "--pool-mib", 73728, "--sample-seconds", 2)
    assert data["dispatch_workers"] == 5
    assert data["sample"]["seconds"] == 2
    assert data["sample"]["used_cpus"] == 40.2
    # Current group has 3.8 cores after the reserve. Its parent has only 1.5.
    assert data["sample"]["additional_workers"] == 1


@pytest.mark.parametrize("value", ["-1", "nan", "inf"])
def test_invalid_sample_duration_is_rejected(check, value):
    run, _ = check
    with pytest.raises(ValueError, match="sample"):
        run("--sample-seconds", value)


@pytest.mark.parametrize(
    "limit,usage,throttled,error",
    [("10000 100000", 1200, 1, True), ("4800000 100000", 900, 1, True), ("4800000 100000", 1200, 2, False)],
)
def test_sampling_handles_accounting_resets_and_throttling(
    check, monkeypatch, limit, usage, throttled, error
):
    from mimicplayground import replay_capacity

    run, group = check

    def advance(_):
        (group / "cpu.max").write_text(limit)
        (group / "cpu.stat").write_text(f"usage_usec {usage}\nnr_throttled {throttled}\n")

    monkeypatch.setattr(replay_capacity, "sleep", advance)
    if error:
        with pytest.raises(ValueError, match="quota|reset"):
            run("--sample-seconds", 2)
    else:
        data = run("--sample-seconds", 2)
        assert data["sample"]["throttled"] and data["sample"]["additional_workers"] == 0
        assert data["dispatch_workers"] == 16
