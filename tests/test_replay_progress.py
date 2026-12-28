import json
from types import SimpleNamespace

import pytest

from mimicplayground import replay_progress as progress
from mimicplayground.evaluate import save
from mimicplayground.replay_queue import queue
from mimicplayground.shards import Journal


def pending(tmp_path, monkeypatch, profiles=("nominal",), reuse=False):
    monkeypatch.setattr(progress, "for_evidence", lambda *a: SimpleNamespace(clips=5, frames=194))
    run = tmp_path / "run"
    stage = "final" if len(profiles) > 1 else "nominal"
    sub = run / "eval" / "ckpt_001150.npz" / f".{stage}.partial"
    sub.mkdir(parents=True)
    save(run / "checkpoints.json", [{"file": sub.parent.name}])
    job = {"stage": stage, "run": str(run), "select": ["last"]}
    item = {"job": job, "state": "running", "priority": 1, "submitted": 0, "id": "a" * 64}
    save(tmp_path / ("a" * 64 + ".json"), item)
    inputs = {
        "split": "full",
        "scope": "bones129k",
        "protocol": "test",
        "clips": 5,
        "profiles": profiles,
    }
    if reuse:
        inputs["reused_profiles"] = {"nominal": {"source": "checked"}}
        profiles = profiles[1:]
    journal = Journal(sub, inputs, 1, 1)
    for i, length, steps in ((1, 80, 40), (0, 100, 100)):
        metrics = {"steps": steps, "progress": steps / length}
        journal.seal(i, [{"id": i, **dict.fromkeys(profiles, metrics)}])
    data = journal.record()
    save(sub / "progress.json", data | {"active_s": 70})
    return sub


def test_remaining_work_uses_control_lengths_and_credits_early_termination(tmp_path, monkeypatch):
    path = pending(tmp_path, monkeypatch)
    before = {p: p.stat().st_mtime_ns for p in path.iterdir()}
    out = queue(SimpleNamespace(directory=tmp_path, operation="progress"))
    assert out["counts"] == {"running": 1}
    assert str(tmp_path) not in json.dumps(out)
    (job,) = out["jobs"]
    (obs,) = job["partial"]
    assert job["run"] == "run" and obs["completed_clips"] == 2
    assert obs["clip_fraction"] == 0.4
    assert obs["work_fraction"] == pytest.approx(180 / 189)
    assert obs["executed_steps"] == 140
    assert obs["steps_per_s"] == 2
    assert obs["projected_remaining_s"] == 4.5
    assert {p: p.stat().st_mtime_ns for p in path.iterdir()} == before


def test_work_excludes_already_scored_profiles(tmp_path, monkeypatch):
    path = pending(tmp_path, monkeypatch, ("nominal", "delay20", "dr"), True)
    obs = progress.inspect(path)
    assert obs["profiles"] == ["delay20", "dr"]
    assert obs["completed_steps"] == 360
    assert obs["executed_steps"] == 280
    assert obs["projected_remaining_s"] == 4.5
    (path / "00000001.part").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="checksum"):
        progress.inspect(path)
    out = queue(SimpleNamespace(directory=tmp_path, operation="progress"))
    assert out["jobs"][0]["partial"][0]["status"] == "unavailable"


def test_no_projection_on_missing_parts_resumes_or_subsets(tmp_path, monkeypatch):
    path = pending(tmp_path, monkeypatch)
    data = json.loads((path / "progress.json").read_text())
    for patch in [{"parts": 3}, {"resumed_clips": 1}, {"active_s": 0}, {"attempt": 2}]:
        save(path / "progress.json", data | patch)
        assert progress.inspect(path)["projected_remaining_s"] is None
    save(path / "progress.json", data)
    manifest = json.loads((path / "inputs.json").read_text())
    manifest["inputs"].update(split="dev", scope="subset")
    save(path / "inputs.json", manifest)
    assert progress.inspect(path)["work_fraction"] is None


def test_no_result_in_progress_if_other_checkpoint_is_selected(tmp_path, monkeypatch):
    path = pending(tmp_path, monkeypatch)
    save(path.parents[2] / "checkpoints.json", [{"file": "ckpt_001151.npz"}])
    result = queue(SimpleNamespace(directory=tmp_path, operation="progress"))
    assert result["jobs"][0]["partial"] == []


def test_progress_only_counts_the_current_frozen_failure_list(tmp_path, monkeypatch):
    path = pending(tmp_path, monkeypatch)
    token = "b" * 64
    job = tmp_path / ("a" * 64 + ".json")
    item = json.loads(job.read_bytes())
    item["job"].update(stage="witness", nomination_sha256=token)
    save(job, item)
    manifest = json.loads((path / "inputs.json").read_bytes())
    manifest["inputs"].update(split="witness", scope="subset", nomination_sha256=token)
    save(path / "inputs.json", manifest)
    path.rename(path.parent / f".witness-{token}.partial")
    args = SimpleNamespace(directory=tmp_path, operation="progress")
    (obs,) = queue(args)["jobs"][0]["partial"]
    assert obs["completed_clips"] == 2 and obs["work_fraction"] is None
    item["job"]["nomination_sha256"] = "c" * 64
    save(job, item)
    assert queue(args)["jobs"][0]["partial"] == []


def test_restarting_dispatcher_does_not_show_old_rate_while_verifying_inputs(tmp_path, monkeypatch):
    pending(tmp_path, monkeypatch)
    path = tmp_path / ("a" * 64 + ".json")
    item = json.loads(path.read_text())
    save(path, item | {"attempts": 2})
    result = queue(SimpleNamespace(directory=tmp_path, operation="progress"))
    obs = result["jobs"][0]["partial"][0]
    assert obs["work_fraction"] > 0
    assert "steps_per_s" not in obs and obs["projected_remaining_s"] is None


def _resumed_pair(tmp_path, monkeypatch):
    path = pending(tmp_path, monkeypatch)
    job = tmp_path / ("a" * 64 + ".json")
    item = json.loads(job.read_text())
    save(job, item | {"attempts": 2, "started": 123.0})
    args = SimpleNamespace(directory=tmp_path, operation="progress", since=None)
    data = json.loads((path / "progress.json").read_text())
    save(path / "progress.json", data | {"attempt": 2, "resumed_clips": 1})
    previous = queue(args)
    args.since = tmp_path / "baseline-snapshot.json"
    save(args.since, previous)
    # This name is distinct from the job ID pattern.
    journal = Journal(path, json.loads((path / "inputs.json").read_text())["inputs"], 1, 1)
    journal.seal(2, [{"id": 2, "nominal": {"steps": 3, "progress": 0.5}}])
    save(
        path / "progress.json",
        data | {"attempt": 2, "resumed_clips": 1, "parts": 3, "clips": 3, "active_s": 71.5},
    )
    return args, path, job


def test_since_uses_only_measured_work_within_one_restart(tmp_path, monkeypatch):
    args, _, _ = _resumed_pair(tmp_path, monkeypatch)
    obs = queue(args)["jobs"][0]["partial"][0]
    assert obs["rate_basis"] == "interval"
    assert obs["measured_s"] == 1.5 and obs["measured_steps"] == 3
    assert obs["steps_per_s"] == 2 and obs["projected_remaining_s"] == 1.5
    snapshot = queue(args)
    save(args.since, snapshot)
    assert queue(args)["jobs"][0]["partial"][0]["projected_remaining_s"] is None


@pytest.mark.parametrize(
    "change", ["attempt", "resumed_clips", "workers", "dispatcher", "clock", "stale", "input"]
)
def test_no_interval_estimate_across_discontinuous_work(tmp_path, monkeypatch, change):
    args, path, job = _resumed_pair(tmp_path, monkeypatch)
    if change in ("dispatcher", "stale"):
        status = json.loads(job.read_text())
        save(job, status | ({"started": 130.1} if change == "dispatcher" else {"state": "blocked"}))
    elif change == "input":
        snap = json.loads(args.since.read_text())
        snap["jobs"][0]["partial"][0]["window_sha256"] = "0" * 64
        save(args.since, snap)
    else:
        data = json.loads((path / "progress.json").read_text())
        data["active_s" if change == "clock" else change] += -5 if change == "clock" else 1
        save(path / "progress.json", data)
    obs = queue(args)["jobs"][0]["partial"][0]
    assert obs["projected_remaining_s"] is None and "steps_per_s" not in obs


def test_sealing_another_part_during_checksum_scan_preserves_the_snapshot(tmp_path, monkeypatch):
    path = pending(tmp_path, monkeypatch)
    completed = progress._completed
    data = json.loads((path / "progress.json").read_text())

    def concurrent_seal(*args):
        # A writer publishes a new part after the coherent file listing.
        journal = Journal(path, json.loads((path / "inputs.json").read_text())["inputs"], 1, 1)
        journal.seal(2, [{"id": 2, "nominal": {"steps": 3, "progress": 0.5}}])
        save(path / "progress.json", data | {"parts": 3, "clips": 3, "active_s": 72})
        return completed(*args)

    monkeypatch.setattr(progress, "_completed", concurrent_seal)
    obs = progress.inspect(path)
    assert obs["completed_clips"] == 2
    assert obs["active_s"] == 70 and obs["executed_steps"] == 140
    monkeypatch.setattr(progress, "_completed", completed)
    assert progress.inspect(path)["completed_clips"] == 3
