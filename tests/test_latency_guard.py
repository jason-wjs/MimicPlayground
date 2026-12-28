"""A pinned logical CPU can still share execution time with another benchmark."""

import json
import os
import sys

import pytest

from mimicplayground import latency_guard as guard
from mimicplayground.evaluate import save


def test_read_online_core_including_smt_ranges(tmp_path):
    spec = tmp_path / "cpu5/topology/thread_siblings_list"
    spec.parent.mkdir(parents=True)
    spec.write_text("0-1,5,8-9\n")
    assert guard.siblings(5, tmp_path) == (0, 1, 5, 8, 9)
    spec.write_text("0-1\n")
    with pytest.raises(ValueError):
        guard.siblings(5, tmp_path)


def test_busy_counters_count_work_once_and_ignore_iowait_and_guest(tmp_path):
    stats = tmp_path / "stat"
    stats.write_text("cpu 1 2 3 4 5 6 7 8\ncpu5 10 1 3 20 40 2 4 1 7 9\ncpu9 6 1 2 3 4 1 1 0\n")
    assert guard.busy((5, 9), stats) == (21, 11)
    with pytest.raises(ValueError, match="counter"):
        guard.busy((4,), stats)


def test_sibling_dispatchers_cannot_measure_simultaneously(tmp_path, monkeypatch):
    monkeypatch.setattr(guard, "siblings", lambda cpu: (0, 4) if cpu in (0, 4) else (1, 5))
    with (
        guard.reserve(tmp_path, 0, 10),
        guard.reserve(tmp_path, 1, 10),
        pytest.raises(guard.Contended, match="reserved"),
        guard.reserve(tmp_path, 4, 10),
    ):
        pytest.fail("SMT sibling must use the same lock")
    with guard.reserve(tmp_path, 4, 10):
        pass


@pytest.mark.parametrize("other", [-1, 101, float("nan")])
def test_invalid_thresholds_are_rejected(tmp_path, monkeypatch, other):
    monkeypatch.setattr(guard, "siblings", lambda cpu: (cpu,))
    with pytest.raises(ValueError), guard.reserve(tmp_path, 1, other):
        pass


def test_foreign_work_on_either_thread_prevents_publication(tmp_path, monkeypatch):
    monkeypatch.setattr(guard, "siblings", lambda cpu: (4, 8))
    monkeypatch.setattr(guard.os, "sched_getaffinity", lambda pid: {4})
    ticks = os.sysconf("SC_CLK_TCK")
    save(tmp_path / "summary.json", {"latency": {"affinity": [4]}})
    with guard.reserve(tmp_path / "lock", 4, 10) as audit:
        start = (100.0, 10.0, (0, 0))
        for sample in ((110, 15, (10 * ticks, 0)), (110, 20, (10 * ticks, 5 * ticks))):
            monkeypatch.setattr(guard, "sample", lambda cpus, sample=sample: sample)
            with pytest.raises(guard.Contended, match="other"):
                audit.finish(start, tmp_path)
            assert not (tmp_path / "isolation.json").exists()
        # A throttled cgroup can leave the physical core idle for much of the replay.
        monkeypatch.setattr(guard, "sample", lambda cpus: (110, 16, (6 * ticks, 0)))
        with pytest.raises(guard.Contended, match="off CPU"):
            audit.finish(start, tmp_path)
        assert not (tmp_path / "isolation.json").exists()
        monkeypatch.setattr(guard, "sample", lambda cpus: (110, 19.8, (10 * ticks, ticks // 10)))
        audit.finish(start, tmp_path)
        proof = json.loads((tmp_path / "isolation.json").read_text())
        assert proof["other_pct"] == pytest.approx(3)
        assert proof["off_cpu_pct"] == pytest.approx(2)
        assert proof["siblings"] == [4, 8]
        audit.cached(tmp_path)
        guard.verify(tmp_path)
        save(tmp_path / "isolation.json", proof | {"siblings": [4, 4]})
        with pytest.raises(ValueError, match="isolation"):
            guard.verify(tmp_path)
        save(tmp_path / "isolation.json", proof | {"off_cpu_pct": 0})
        with pytest.raises(ValueError, match="isolation"):
            guard.verify(tmp_path)
        save(tmp_path / "isolation.json", proof | {"other_pct": 0})
        with pytest.raises(ValueError, match="isolation"):
            audit.cached(tmp_path)
        save(tmp_path / "isolation.json", proof)
        save(tmp_path / "summary.json", {"latency": {"affinity": [8]}})
        with pytest.raises(ValueError, match="isolation"):
            audit.cached(tmp_path)


def test_contended_latency_is_discarded_before_rename(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from mimicplayground import score
    from mimicplayground.catalog import BONES

    train = {
        "protocol": BONES.protocol,
        "scope": BONES.scope,
        "states": "x",
        "revision": "y",
        "fixture_sha256": "z",
    }
    save(tmp_path / "run.json", train | {"status": "completed"})
    save(tmp_path / "checkpoints.json", [{"file": "weight"}])
    policy = tmp_path / "export/policy.onnx"
    policy.parent.mkdir()
    monkeypatch.setattr(score, "policy_for", lambda *args: policy)

    def replay(path, xml, target, *args, **kwargs):
        target.mkdir()
        save(target / "summary.json", {"latency": {"affinity": [4]}})
        return {"states": "x", "profiles": {"nominal": {"failed": 0}}}

    monkeypatch.setattr(score, "evaluate", replay)
    values = iter([(0, 0, (0, 0)), (10, 4, (1000, 0))])
    monkeypatch.setattr(guard, "sample", lambda cpus: next(values))
    monkeypatch.setattr(guard.os, "sysconf", lambda k: 100)
    monkeypatch.setattr(guard.os, "sched_getaffinity", lambda pid: {4})
    args = SimpleNamespace(
        stage="latency",
        run=tmp_path,
        store=tmp_path,
        select=["last"],
        xml=tmp_path,
        selection=lambda *a: (train, []),
        isolation=guard.Isolation(4, (4, 8), 10),
    )
    with pytest.raises(guard.Contended):
        score.score_run(args)
    assert list(policy.parent.iterdir()) == []


def test_dispatcher_blocks_a_busy_core_without_starting_a_replay(tmp_path, monkeypatch, capsys):
    from mimicplayground import cli, replay_queue

    def mplay(*args):
        monkeypatch.setattr(sys, "argv", ["mplay", "queue", *map(str, args)])
        cli.main()
        return json.loads(capsys.readouterr().out)

    spool, locks, run = tmp_path / "q", tmp_path / "locks", tmp_path / "run"
    run.mkdir()
    save(run / "run.json", {"status": "completed"})
    mplay("add", spool, run, "--stage", "latency", "--store", tmp_path, "--python", sys.executable)
    cpus = os.sched_getaffinity(0)
    cpu = min(cpus)
    cmd = ("run", spool, "--latency-cpu", cpu, "--latency-lock-dir", locks, "--max-other-cpu-pct", 5)
    monkeypatch.setattr(replay_queue, "limits", lambda: {"cpus": 4, "available_mib": 60000})
    seen = []

    def measured(args):
        seen.append((args.isolation.max_other_pct, os.sched_getaffinity(0)))
        return {"scored": 1}

    monkeypatch.setattr(replay_queue, "score_run", measured)
    with guard.reserve(locks, cpu, 5):
        assert mplay(*cmd)["counts"] == {"blocked": 1}
    assert seen == [] and os.sched_getaffinity(0) == cpus
    assert mplay(*cmd)["counts"] == {"done": 1}
    assert seen == [(5, {cpu})] and os.sched_getaffinity(0) == cpus
