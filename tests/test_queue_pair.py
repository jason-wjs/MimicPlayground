"""A queue speed comparison must keep fixed work, worker count and independent runs."""

import json
import runpy
from pathlib import Path

import pytest

audit = runpy.run_path(str(Path(__file__).resolve().parents[1] / "benchmarks/cpu_replay_v1/queue_pair.py"))


def test_released_trials_match_the_two_development_policies():
    root = Path(__file__).resolve().parents[1] / "benchmarks"
    data = json.loads((root / "cpu_replay_v1/queue-pair.json").read_text())
    dev = json.loads((root / "g1_dev_v1/bones129k.json").read_text())
    assert data["diagnostic_only"] is True and data["count"] == dev["clips"] == 512
    for field in ("ids_sha256", "fixture_sha256", "xml_sha256", "protocol", "mujoco", "ort"):
        assert data[field] == dev[field]
    assert [p["seed"] for p in data["policies"]] == [1, 2]
    for policy in data["policies"]:
        (run,) = [
            r
            for r in dev["runs"]
            if r["method"] == data["method"] and r["recipe"] == data["recipe"] and r["seed"] == policy["seed"]
        ]
        assert all(policy[k] == run[k] for k in ("policy_sha256", "checkpoint_sha256"))
        assert policy["changed_clips"] == 0
        assert policy["steps"] == {p: r["steps"] for p, r in run["profiles"].items()}
    assert [t["parallel_jobs"] for t in data["trials"]] == [2, 1, 1, 2]
    for t in data["trials"]:
        assert t["parallel_jobs"] * t["workers_per_job"] == data["workers"] == 2
        assert t["scoring_s"] + t["outside_scoring_s"] == pytest.approx(t["queue_s"])
        assert 0 <= t["scoring_overlap_s"] <= t["scoring_s"] <= t["queue_s"]
        assert t["worker_seconds"] == pytest.approx(t["workers_per_job"] * sum(t["replay_s_by_seed"]))


def trial(tmp_path, concurrency):
    workers = 2 // concurrency
    jobs = []
    rows = {}
    for seed in (1, 2):
        start = 101 if concurrency == 2 or seed == 1 else 105
        folder = str(tmp_path / str(concurrency) / f"s{seed}")
        jobs.append(
            {
                "job": {"stage": "dev", "run": folder, "batch": 96, "select": [audit["SAVE"]]},
                "state": "done",
                "attempts": 1,
                "workers": workers,
                "resources": {"cpus": 2},
                "result": {"run": folder, "stage": "dev", "scored": 1},
                "submitted": 90,
                "started": start,
                "finished": start + 4,
            }
        )
        rows[seed] = {"workers": workers, "batch": 96, "replay_s": 3.8, "resumed_clips": 0, "attempts": 1}
    return {"counts": {"done": 2}, "jobs": jobs}, rows


@pytest.mark.parametrize("parallel", [1, 2])
def test_interval_is_the_union_and_order_does_not_change_it(tmp_path, parallel):
    drain, rows = trial(tmp_path, parallel)
    drain["jobs"].reverse()
    result = audit["timing"](tmp_path, parallel, 100, 110, drain, rows)
    assert result["queue_s"] == 10
    assert result["scoring_s"] == (8 if parallel == 1 else 4)
    assert result["outside_scoring_s"] == (2 if parallel == 1 else 6)
    assert result["worker_seconds"] == pytest.approx(7.6 * (2 // parallel))
    assert str(tmp_path) not in json.dumps(result)


@pytest.mark.parametrize(
    "change",
    [
        lambda q, r: q.update(counts={"blocked": 1, "done": 1}),
        lambda q, r: q["jobs"][1].update(started=104.9),
        lambda q, r: q["jobs"][0].update(finished=112),
        lambda q, r: q["jobs"][0].update(started=float("nan")),
        lambda q, r: q["jobs"][0].update(attempts=2),
        lambda q, r: q["jobs"][0]["resources"].update(cpus=3),
        lambda q, r: q["jobs"][1]["job"].update(stage="quick"),
        lambda q, r: q["jobs"][1]["job"].update(select=["last"]),
        lambda q, r: q["jobs"][1]["job"].update(run=q["jobs"][0]["job"]["run"]),
        lambda q, r: q["jobs"][1]["result"].update(scored=0),
        lambda q, r: r[2].update(workers=1),
        lambda q, r: r[1].update(attempts=2),
        lambda q, r: r[2].update(resumed_clips=96),
        lambda q, r: r[1].update(batch=48),
        lambda q, r: r[1].update(replay_s=4.1),
    ],
)
def test_wrong_work_or_clock_is_rejected(tmp_path, change):
    drain, rows = trial(tmp_path, 1)
    change(drain, rows)
    with pytest.raises(ValueError):
        audit["timing"](tmp_path, 1, 100, 110, drain, rows)


def test_required_reversed_order_and_distinct_trials(tmp_path):
    log = tmp_path / "main.log"
    log.write_text("START 2 99.0\nDONE 2 103.1\nSTART 1 109\nDONE 1 128.8\n")
    assert audit["windows"](tmp_path, (2, 1)) == [(2, 99.0, 103.1), (1, 109.0, 128.8)]
    with pytest.raises(ValueError):
        audit["windows"](tmp_path, (1, 2))
    log.write_text(log.read_text() + "START 1 222.6\n")
    with pytest.raises(ValueError):
        audit["windows"](tmp_path, (2, 1))
