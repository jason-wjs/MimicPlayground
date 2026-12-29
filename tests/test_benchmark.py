"""One completed training run, guarded CPU stages, then the usual leaderboard."""

import json
import os
import sys

import pytest

from mimicplayground import cli, replay_queue
from mimicplayground.catalog import BONES
from mimicplayground.compare import read
from mimicplayground.data import sha
from mimicplayground.evaluate import save


def invoke(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["mplay", "benchmark", *map(str, args)])
    cli.main()
    return json.loads(capsys.readouterr().out)


@pytest.fixture
def training(tmp_path, monkeypatch):
    run = tmp_path / "training"
    weights = run / "weights"
    weights.mkdir(parents=True)
    script = tmp_path / "trusted adapter.py"
    script.write_text("# trainer and export")
    save(
        run / "run.json",
        {
            "scope": BONES.scope,
            "protocol": BONES.protocol,
            "recipe": "official",
            "method": "local-v2",
            "commit": "b" * 40,
            "external_adapter_sha256": sha(script),
            "adapter_contract_sha256": "d" * 64,
            "seed": 1,
            "gpu": "NVIDIA H100, 81559, GPU-private",
            "status": "completed",
            "budget_s": 1800,
        },
    )
    (weights / "train_log.csv").write_text("iteration,sim_steps,loss,it_per_s\n1,30,0.4,200\n")
    ledger = []
    for i in (1, 2):
        path = weights / f"ckpt_{i:06}.npz"
        path.write_text(str(i))
        ledger.append({"file": path.name, "sha256": sha(path), "seconds": i * 30})
    save(run / "checkpoints.json", ledger)
    monkeypatch.setattr(replay_queue, "limits", lambda: {"cpus": 32, "available_mib": 65536})
    return [run, "--python", sys.executable, "--adapter", script]


@pytest.fixture
def real(training, tmp_path):
    return [
        *training,
        "--store",
        tmp_path,
        "--workers",
        4,
        "--latency-cpu",
        min(os.sched_getaffinity(0)),
        "--latency-lock-dir",
        tmp_path / "locks",
        "--out",
        tmp_path / "public",
    ]


def test_one_training_to_report_uses_the_queue_and_rechecks_on_retry(real, monkeypatch, capsys):
    affinity = os.sched_getaffinity(0)
    seen = []
    run, out = real[0], real[-1]

    def score(args):
        seen.append(args.stage)
        assert args.verify_cached and args.select == ["last"] and args.adapter == real[4]
        assert args.run == run
        if args.stage == "latency":
            assert os.sched_getaffinity(0) == {min(affinity)} and args.isolation.cpu == min(affinity)
            assert args.workers == 1 and not args.resume and not getattr(args, "reuse_nominal", False)
        else:
            assert os.sched_getaffinity(0) == affinity and args.isolation is None
            assert args.workers == 4 and args.resume and args.reuse_nominal
            if seen.count("final") == 1:
                raise replay_queue.MemoryPressure("temporary pressure")
        return {"scored": 1}

    def load(roots, smoke, *args):
        assert roots == [run] and not smoke
        assert seen == ["latency", "final"] * 2
        return [
            [
                {
                    "run": "local-v2-official-s1",
                    "method": "local-v2",
                    "seed": 1,
                    "scope": BONES.scope,
                    "failed": 3,
                    "mpjpe_mm": 10,
                    "full": True,
                    "complete": True,
                    "seconds": 60,
                }
            ]
        ]

    def release(path, roots, data, baseline, **kwargs):
        assert path == out and roots == [run] and baseline is None
        assert data["scope"] == BONES.scope and kwargs["paired_conditions"]
        path.mkdir()

    monkeypatch.setattr(replay_queue, "score_run", score)
    monkeypatch.setattr(cli, "load_runs", load)
    monkeypatch.setattr(cli, "release", release)
    args = [*real, "--reuse-nominal"]
    with pytest.raises(RuntimeError, match="temporary pressure"):
        invoke(monkeypatch, capsys, *args)
    assert not out.exists() and os.sched_getaffinity(0) == affinity
    queue = run / "benchmark-queue"
    assert replay_queue.status(queue)["counts"] == {"done": 1, "blocked": 1}
    save(queue / ("f" * 64 + ".json"), {"id": "f" * 64, "state": "queued", "priority": 1, "submitted": 0})
    result = invoke(monkeypatch, capsys, *args)
    assert out.is_dir() and not result["pareto"] and result["fixed_budget"][0]["failed"] == 3
    assert replay_queue.status(queue)["counts"] == {"done": 2, "queued": 1}
    assert os.sched_getaffinity(0) == affinity
    with pytest.raises(ValueError, match="fresh"):
        invoke(monkeypatch, capsys, *args)
    assert seen == ["latency", "final"] * 2


def test_failure_stops_before_the_next_stage_or_report_and_rejects_a_changed_job(real, monkeypatch, capsys):
    def score(args):
        assert args.stage == "latency"
        raise ValueError("bad parity")

    affinity = os.sched_getaffinity(0)
    monkeypatch.setattr(replay_queue, "score_run", score)
    with pytest.raises(RuntimeError, match="bad parity"):
        invoke(monkeypatch, capsys, *real)
    assert not real[-1].exists() and os.sched_getaffinity(0) == affinity
    queue = real[0] / "benchmark-queue"
    item = next(j for j in replay_queue.status(queue)["jobs"] if j["state"] == "failed")
    item["job"]["python"] = "untrusted"
    save(queue / (item["id"] + ".json"), item)
    with pytest.raises(ValueError, match="identity"):
        invoke(monkeypatch, capsys, *real)


@pytest.mark.parametrize(
    "fault", ["cpu", "lock", "output", "bad_log", "changed", "scope", "pilot", "script", "pool"]
)
def test_invalid_request_stops_before_the_first_replay(real, fault, monkeypatch, capsys):
    run = real[0]
    if fault in ("cpu", "lock", "output"):
        start = real.index({"cpu": "--latency-cpu", "lock": "--latency-lock-dir", "output": "--out"}[fault])
        del real[start : start + 2]
    elif fault == "bad_log":
        (run / "weights/train_log.csv").write_text("iteration,sim_steps,loss,it_per_s\n1,30,nan,200\n")
    elif fault == "changed":
        (run / "weights/ckpt_000001.npz").write_text("replaced")
    elif fault == "scope":
        save(run / "run.json", read(run / "run.json") | {"scope": "smoke"})
    elif fault == "pilot":
        (run / "pilot.txt").touch()
    elif fault == "script":
        real[4].write_text("changed")
    elif fault == "pool":
        real.extend(["--pool-cpus", 4])
    monkeypatch.setattr(replay_queue, "score_run", lambda _: pytest.fail("unexpected replay"))
    with pytest.raises(ValueError):
        invoke(monkeypatch, capsys, *real)


def test_smoke_runs_only_the_synthetic_stage_and_cannot_publish(training, tmp_path, monkeypatch, capsys):
    run = training[0]
    save(run / "run.json", read(run / "run.json") | {"scope": "smoke", "gpu": None})
    args = [*training, "--smoke"]
    seen = []

    def score(job):
        assert job.stage == "final" and job.store is None and job.select == ["all"]
        seen.append(job.stage)
        return {"scored": 2}

    monkeypatch.setattr(replay_queue, "score_run", score)
    monkeypatch.setattr(
        cli,
        "load_runs",
        lambda paths, smoke, *_: [
            [
                {
                    "run": "smoke",
                    "scope": "smoke",
                    "method": "local-v2",
                    "seed": 1,
                    "failed": 4,
                    "mpjpe_mm": 25,
                    "seconds": 60,
                    "full": True,
                }
            ]
        ],
    )
    for flags in (["--out", tmp_path / "public"], ["--latency-cpu", 0], ["--reuse-nominal"]):
        with pytest.raises(ValueError, match="smoke"):
            invoke(monkeypatch, capsys, *args, *flags)
    assert invoke(monkeypatch, capsys, *args)["scope"] == "smoke"
    assert seen == ["final"] and not (tmp_path / "public").exists()
