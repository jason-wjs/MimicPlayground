import json
import threading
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


@pytest.mark.parametrize("reuse", [False, True])
def test_initial_full_batch_has_a_work_budget_but_no_observed_rate(tmp_path, monkeypatch, reuse):
    path = pending(tmp_path, monkeypatch, ("nominal", "delay20", "dr"), reuse)
    root = path.parents[2]
    save(root / "run.json", {"scope": "bones129k", "protocol": "test", "status": "completed"})
    job = tmp_path / ("a" * 64 + ".json")
    record = json.loads(job.read_text())
    record["job"]["reuse_nominal"] = reuse
    save(job, record)
    (path / "progress.json").unlink()
    args = SimpleNamespace(directory=tmp_path, operation="progress", steps_per_core_s=10)
    # A part without a corresponding progress file is ambiguous.
    assert queue(args)["work"]["omitted"] == {"unavailable": 1}
    for part in path.glob("*.part"):
        part.unlink()
    out = queue(args)
    (obs,) = out["jobs"][0]["partial"]
    assert obs["status"] == "awaiting_first_batch"
    assert obs["work_fraction"] == 0 and obs["completed_steps"] == obs["executed_steps"] == 0
    assert "steps_per_s" not in obs and obs["projected_remaining_s"] is None
    assert "window_sha256" not in obs and obs["last_write_age_s"] >= 0
    assert out["work"]["remaining_steps"] == (3 - int(reuse)) * 189
    assert list(path.iterdir()) == [path / "inputs.json"]
    prior = tmp_path / "before.json"
    save(prior, out)
    journal = Journal(path, json.loads((path / "inputs.json").read_bytes())["inputs"], 1, 1)
    row = {key: {"steps": 1, "progress": 1.0} for key in obs["profiles"]}
    journal.seal(0, [{"id": 0, **row}])
    completed = queue(SimpleNamespace(**vars(args), since=prior))
    assert completed["work"]["remaining_steps"] == (3 - int(reuse)) * 188
    assert completed["jobs"][0]["partial"][0]["projected_remaining_s"] is None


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


def test_fast_counters_read_no_parts_and_never_project(tmp_path, monkeypatch):
    import sys

    from mimicplayground import cli

    first, second = tmp_path / "initial", tmp_path / "stress"
    first_path = pending(first, monkeypatch)
    pending(second, monkeypatch, ("nominal", "delay20", "dr"), reuse=True)
    before = {p: p.stat().st_mtime_ns for p in first_path.iterdir()}
    monkeypatch.setattr(progress, "_batches", lambda *args: pytest.fail("read a batch"))
    original = type(first_path).glob

    def no_list(path, *args, **kwargs):
        assert not path.name.endswith(".partial"), "listed journal"
        assert path.name != "eval", "visited unrelated checkpoints"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(type(first_path), "glob", no_list)
    args = SimpleNamespace(directory=first, operation="progress", counters_only=True, additional=[second])
    out = queue(args)
    assert out["counts"] == {"running": 2}
    assert str(tmp_path) not in json.dumps(out)
    for q, profiles in (("initial", ["nominal"]), ("stress", ["delay20", "dr"])):
        (obs,) = out["queues"][q]["jobs"][0]["partial"]
        assert obs["status"] == "counters_only" and obs["profiles"] == profiles
        assert obs["completed_clips"] == 2 and obs["clip_fraction"] == 0.4
        assert obs["workers"] == obs["attempt"] == 1 and obs["active_s"] == 70
        assert obs["last_write_age_s"] >= 0 and obs["parts"] == 2
        assert obs["work_fraction"] is obs["projected_remaining_s"] is None
        assert not {"completed_steps", "executed_steps", "window_sha256", "steps_per_s"} & obs.keys()
    monkeypatch.setattr(sys, "argv", ["mplay", "queue", "progress", str(first), "--counters-only"])
    cli.main()
    assert {p: p.stat().st_mtime_ns for p in first_path.iterdir()} == before


def test_counters_never_treat_a_missing_or_impossible_record_as_zero_work(tmp_path, monkeypatch):
    path = pending(tmp_path, monkeypatch)
    args = SimpleNamespace(directory=tmp_path, operation="progress", counters_only=True)
    record = path / "progress.json"
    original = json.loads(record.read_text())
    for bad in ({"clips": 6}, {"clips": -1}, {"parts": True}, {"parts": 4}, {"active_s": -1}):
        save(record, original | bad)
        assert queue(args)["jobs"][0]["partial"] == [{"status": "unavailable"}]
    record.unlink()
    assert queue(args)["jobs"][0]["partial"] == [{"status": "unavailable"}]


@pytest.mark.parametrize("options", [{"since": "missing.json"}, {"steps_per_core_s": 2}, {"readers": 2}])
def test_no_work_options_with_counters_only(tmp_path, monkeypatch, options):
    pending(tmp_path, monkeypatch)
    args = SimpleNamespace(directory=tmp_path, operation="progress", counters_only=True, **options)
    with pytest.raises(ValueError, match="--counters-only"):
        queue(args)


def test_capacity_covers_open_and_waiting_full_jobs_without_double_charging_nominal(tmp_path, monkeypatch):
    import sys

    first, next_q = tmp_path / "initial", tmp_path / "stress"
    path = pending(first, monkeypatch)
    root = path.parents[2]
    save(root / "run.json", {"scope": "bones129k", "protocol": "test", "status": "completed"})
    next_q.mkdir()
    for number, stage in enumerate(("final", "dev", "nominal"), 1):
        key = str(number) * 64
        job = {"stage": stage, "run": str(root), "select": ["last"]}
        if stage == "final":
            job["reuse_nominal"] = True
        elif stage == "nominal":
            job.update(unresolved="100", select=["all"])
        entry = {"job": job, "state": "queued", "id": key, "priority": number, "submitted": 0}
        save(next_q / (key + ".json"), entry)
    args = SimpleNamespace(directory=first, operation="progress", additional=[next_q], steps_per_core_s=2)
    out = queue(args)
    assert str(tmp_path) not in json.dumps(out)
    assert out["work"]["estimated_jobs"] == 2
    assert out["work"]["omitted"] == {"subset": 1, "selection": 1}
    assert out["work"]["remaining_steps"] == 9 + 2 * 189
    assert out["work"]["core_hours"] == pytest.approx(387 / 7200)
    active, queued = [v["jobs"][0] for v in out["queues"].values()]
    assert active["remaining_steps"] == 9
    assert queued["remaining_steps"] == 378
    assert "work" not in queue(SimpleNamespace(directory=first, operation="progress"))
    from mimicplayground import cli

    monkeypatch.setattr(sys, "argv", ["mplay", "queue", "progress", str(first), "--steps-per-core-s", "2"])
    cli.main()


@pytest.mark.parametrize("stage,reuse", [("nominal", False), ("final", False), ("final", True)])
def test_work_estimates_match_actual_profile_counts_after_a_restart(tmp_path, monkeypatch, stage, reuse):
    profiles = ("nominal",) if stage == "nominal" else ("nominal", "delay20", "dr")
    path = pending(tmp_path, monkeypatch, profiles, reuse)
    root = path.parents[2]
    save(root / "run.json", {"scope": "bones129k", "protocol": "test", "status": "completed"})
    job = tmp_path / ("a" * 64 + ".json")
    item = json.loads(job.read_text())
    item["job"]["reuse_nominal"] = reuse
    save(job, item | {"attempts": 2, "state": "blocked"})
    args = SimpleNamespace(directory=tmp_path, operation="progress", steps_per_core_s=10)
    out = queue(args)
    assert out["work"]["remaining_steps"] == 9 * (len(profiles) - int(reuse))
    assert out["jobs"][0]["partial"][0]["projected_remaining_s"] is None
    (path / "00000001.part").write_bytes(b"truncated")
    assert queue(args)["work"]["omitted"] == {"unavailable": 1}
    assert queue(args)["work"]["core_hours"] is None


@pytest.mark.parametrize("rate", [0, -1, True, float("nan"), float("inf")])
def test_invalid_capacity_rate_is_rejected(rate, tmp_path):
    with pytest.raises(ValueError, match="steps-per-core"):
        queue(SimpleNamespace(directory=tmp_path, operation="progress", steps_per_core_s=rate))


def test_capacity_rejects_two_queues_for_the_same_final_save(tmp_path, monkeypatch):
    q, other = tmp_path / "first", tmp_path / "duplicate"
    path = pending(q, monkeypatch)
    save(path.parents[2] / "run.json", {"scope": "bones129k", "protocol": "test", "status": "completed"})
    other.mkdir()
    item = "a" * 64 + ".json"
    (other / item).write_bytes((q / item).read_bytes())
    with pytest.raises(ValueError, match="same"):
        queue(SimpleNamespace(directory=q, additional=[other], operation="progress", steps_per_core_s=1200))


@pytest.mark.parametrize("reuse", [True, False])
def test_starting_full_replay_retains_the_queued_budget_without_inventing_progress(tmp_path, reuse):
    run = tmp_path / "training"
    run.mkdir()
    save(run / "run.json", {"scope": "full323k", "protocol": "full323k-g1-h100-v1", "status": "completed"})
    save(run / "checkpoints.json", [{"file": "last.pt"}])
    key = "c" * 64
    path = tmp_path / (key + ".json")
    args = SimpleNamespace(directory=tmp_path, operation="progress", steps_per_core_s=1250)
    job = {"run": str(run), "select": ["last"], "stage": "final", "reuse_nominal": reuse}

    def snapshot(state, **options):
        save(path, {"id": key, "job": job | options, "priority": 1, "submitted": 1, "state": state})
        return queue(args)

    waiting = snapshot("queued")
    startup = snapshot("running")
    assert waiting["work"] == startup["work"]
    assert startup["work"]["remaining_steps"] == (3 - int(reuse)) * 216_183_443
    assert startup["jobs"][0]["partial"] == []
    assert startup["jobs"][0]["estimate_basis"] == "before_journal"
    for state in ("failed", "blocked"):
        assert snapshot(state)["work"]["omitted"] == {"unavailable": 1}
    assert snapshot("running", unresolved="100")["work"]["omitted"] == {"selection": 1}
    assert not (run / "eval").exists()
    stage = run / "eval/last.pt"
    (stage / ".final.partial").mkdir(parents=True)
    assert snapshot("running")["work"]["omitted"] == {"unavailable": 1}
    (stage / ".final.partial").rename(stage / "final")
    assert snapshot("running")["work"]["omitted"] == {"unavailable": 1}


def test_capacity_treats_waiting_training_and_pending_publication_as_unknown(tmp_path):
    run = tmp_path / "training"
    run.mkdir()
    key = "b" * 64
    job = {"run": str(run), "select": ["last"], "stage": "final"}
    save(
        tmp_path / (key + ".json"), {"id": key, "job": job, "priority": 1, "submitted": 1, "state": "queued"}
    )
    args = SimpleNamespace(directory=tmp_path, operation="progress", steps_per_core_s=1250)
    assert queue(args)["work"]["core_hours"] is None
    info = {"scope": "full323k", "protocol": "full323k-g1-h100-v1", "status": "running"}
    save(run / "run.json", info)
    save(run / "checkpoints.json", [{"file": "policy.pt"}])
    assert queue(args)["work"]["omitted"] == {"unavailable": 1}
    save(run / "run.json", info | {"status": "completed"})
    assert queue(args)["work"]["remaining_steps"] == 3 * (216506882 - 323439)
    (run / "eval/policy.pt/final").mkdir(parents=True)
    assert queue(args)["work"]["remaining_steps"] is None


@pytest.mark.parametrize("gate", [{"unresolved": "100"}, {"quality_gates": {"mpjpe_mm": 16}}])
def test_budget_a_named_early_save_without_charging_the_last_save_twice(tmp_path, monkeypatch, gate):
    path = pending(tmp_path, monkeypatch)
    run = path.parents[2]
    save(run / "run.json", {"scope": "bones129k", "protocol": "test", "status": "completed"})
    early, last = path.parent.name, "ckpt_002400.npz"
    save(run / "checkpoints.json", [{"file": early}, {"file": last}])
    active = tmp_path / ("a" * 64 + ".json")
    item = json.loads(active.read_bytes())
    item["job"].update(select=[early], **gate)
    save(active, item)
    waiting = tmp_path / ("b" * 64 + ".json")
    second = item | {
        "job": {"stage": "nominal", "run": str(run), "select": ["last"]},
        "id": "b" * 64,
        "state": "queued",
    }
    save(waiting, second)
    args = SimpleNamespace(directory=tmp_path, operation="progress", steps_per_core_s=1000)
    result = queue(args)
    assert sorted(j["remaining_steps"] for j in result["jobs"]) == [9, 189]
    assert result["work"]["estimated_jobs"] == 2
    second["job"]["select"] = [early]
    second["state"] = "running"
    save(waiting, second)
    with pytest.raises(ValueError, match="same replay"):
        queue(args)


@pytest.mark.parametrize(
    "second,expected",
    [
        ({"stage": "final"}, ["nominal"]),
        ({"stage": "nominal"}, ["nominal"]),
        ({"stage": "final", "reuse_nominal": True}, []),
        ({"stage": "nominal", "batch": 12}, []),
        ({"stage": "nominal", "xml": "other.xml"}, []),
    ],
)
def test_estimate_flags_possible_overlap_across_copies_without_discounting_work(tmp_path, second, expected):
    dirs = []
    info = {"scope": "bones129k", "protocol": "boneseed-g1-h100-v1", "status": "completed"}
    ck = {"file": "ckpt_001200.npz", "seconds": 61.11, "sha256": "a" * 64}
    for i in range(3):
        run = tmp_path / f"copy{i}"
        run.mkdir()
        directory = tmp_path / f"queue{i}"
        directory.mkdir()
        dirs.append(directory)
        save(run / "run.json", info)
        record = ck if i < 2 else ck | {"sha256": "f" * 64}
        save(run / "checkpoints.json", [record])
        job = {"run": str(run), "select": ["last"], "xml": "model.xml", "batch": 96, "stage": "nominal"}
        if i == 1:
            job.update(second, select=[ck["file"]])
        key = str(i) * 64
        save(
            directory / (key + ".json"),
            {"id": key, "job": job, "priority": 1, "submitted": 1, "state": "queued"},
        )

    def snapshot(paths):
        return queue(
            SimpleNamespace(
                directory=paths[0], additional=paths[1:], operation="progress", steps_per_core_s=1250
            )
        )

    result = snapshot(dirs)
    assert result == snapshot(dirs[::-1])
    extra = (2 if second["stage"] == "final" else 0) - int(second.get("reuse_nominal", False))
    assert result["work"]["remaining_steps"] == (3 + extra) * 47_204_016
    assert result["work"]["estimated_jobs"] == 3
    assert result["work"].get("possible_overlap_groups", 0) == bool(expected)
    jobs = [result["queues"][d.name]["jobs"][0] for d in dirs]
    for j in jobs[:2]:
        assert j.get("possible_overlap") == ({"group": 1, "profiles": expected} if expected else None)
    assert "possible_overlap" not in jobs[2]
    rendered = json.dumps(result)
    assert all(private not in rendered for private in (str(tmp_path), "model.xml", ck["sha256"], ck["file"]))


def test_count_only_a_single_unambiguous_ledger_entry_for_waiting_jobs(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    save(run / "run.json", {"scope": "bones129k", "protocol": "boneseed-g1-h100-v1", "status": "completed"})
    first, last = "ckpt_001200.npz", "ckpt_001800.npz"
    save(run / "checkpoints.json", [{"file": first}, {"file": last}])
    key = "a" * 64
    path = tmp_path / (key + ".json")
    args = SimpleNamespace(directory=tmp_path, operation="progress", steps_per_core_s=1250)

    def work(selection, **options):
        job = {"stage": "nominal", "run": str(run), "select": selection, **options}
        save(path, {"id": key, "job": job, "priority": 1, "submitted": 1, "state": "queued"})
        return queue(args)["work"]

    assert work([first])["remaining_steps"] == 47_204_016
    assert work([first], stage="final", reuse_nominal=True)["remaining_steps"] == 2 * 47_204_016
    for selection in ([first, last], ["all"], [], None, ["unknown"], ["../outside"]):
        assert work(selection)["remaining_steps"] is None
    assert work([first], unresolved="100")["omitted"] == {"selection": 1}
    for opts in ({}, {"stage": "final", "reuse_nominal": True}):
        assert work([first], quality_gates={"dr_failed": 40}, **opts)["omitted"] == {"selection": 1}
    save(run / "checkpoints.json", [{"file": first}, {"file": first}])
    assert work([first])["remaining_steps"] is None


def test_parallel_progress_reads_the_same_sealed_parts_without_writing(tmp_path, monkeypatch):
    path = pending(tmp_path, monkeypatch, ("nominal", "delay20", "dr"), True)
    before = {p: p.read_bytes() for p in path.iterdir()}
    args = SimpleNamespace(directory=tmp_path, operation="progress")
    serial = queue(args)["jobs"][0]["partial"][0]
    both = threading.Barrier(2)
    read = progress.read_part

    def overlap(file, token):
        both.wait(timeout=5)
        return read(file, token)

    monkeypatch.setattr(progress, "read_part", overlap)
    args.readers = 2
    parallel = queue(args)["jobs"][0]["partial"][0]
    assert parallel.pop("last_write_age_s") >= serial.pop("last_write_age_s")
    assert parallel == serial
    assert {p: p.read_bytes() for p in path.iterdir()} == before


def test_parallel_scan_still_checks_cross_part_identity_and_checksums(tmp_path, monkeypatch):
    path = pending(tmp_path, monkeypatch)
    data = json.loads((path / "progress.json").read_bytes())
    journal = Journal(path, json.loads((path / "inputs.json").read_text())["inputs"], 1, 1)
    journal.seal(1, [{"id": 0, "nominal": {"steps": 2, "progress": 1}}])
    save(path / "progress.json", data)
    with pytest.raises(ValueError, match="selection"):
        progress.inspect(path, readers=3)
    (path / "00000001.part").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="checksum"):
        progress.inspect(path, readers=2)
    for readers in (0, -1, True):
        with pytest.raises(ValueError, match="readers"):
            queue(SimpleNamespace(directory=tmp_path, operation="progress", readers=readers))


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


def test_fleet_progress_matches_intervals_by_queue_name_and_skips_new_jobs(tmp_path, monkeypatch):
    q1 = tmp_path / "first"
    q2 = tmp_path / "second"
    q3 = tmp_path / "third"
    args, _, _ = _resumed_pair(q1, monkeypatch)
    pending(q2, monkeypatch)
    pending(q3, monkeypatch)
    prior = tmp_path / "before.json"
    save(prior, {"queues": {"first": json.loads(args.since.read_bytes())}})
    args.directory, args.additional, args.since, args.readers = q2, [q1, q3], prior, 2
    result = queue(args)
    assert str(tmp_path) not in json.dumps(result)
    assert result["counts"] == {"running": 3}
    assert list(result["queues"]) == ["second", "first", "third"]
    for k, obj in result["queues"].items():
        (job,) = obj["jobs"]
        (snapshot,) = job["partial"]
        assert snapshot["projected_remaining_s"] == (1.5 if k == "first" else None)
    args.additional = [q2]
    with pytest.raises(ValueError, match="distinct"):
        queue(args)
    args.additional = [tmp_path / "unknown"]
    with pytest.raises(ValueError, match="exist"):
        queue(args)
    args.additional = []
    with pytest.raises(ValueError, match="single-queue"):
        queue(args)
    args.additional, args.since = [q1], q1 / "baseline-snapshot.json"
    with pytest.raises(ValueError, match="multi-queue"):
        queue(args)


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


@pytest.mark.parametrize("readers", [1, 3])
@pytest.mark.parametrize("when", ["during", "after"])
def test_a_new_seal_during_listing_gets_a_coherent_work_estimate(tmp_path, monkeypatch, readers, when):
    path = pending(tmp_path, monkeypatch)
    manifest = json.loads((path / "inputs.json").read_text())["inputs"]
    journal = Journal(path, manifest, 1, 1)
    data = json.loads((path / "progress.json").read_text())
    glob = type(path).glob
    listings = scans = 0

    def racing_listing(folder, pattern):
        nonlocal listings
        if folder != path or not pattern.endswith(".part"):
            return glob(folder, pattern)
        listings += 1
        result = list(glob(folder, pattern))
        if listings == 1:
            journal.seal(2, [{"id": 2, "nominal": {"steps": 3, "progress": 0.5}}])
            save(path / "progress.json", data | {"parts": 3, "clips": 3, "active_s": 72})
            if when == "during":
                result = list(glob(folder, pattern))
        return iter(result)

    completed = progress._completed

    def once(*args):
        nonlocal scans
        scans += 1
        return completed(*args)

    monkeypatch.setattr(type(path), "glob", racing_listing)
    monkeypatch.setattr(progress, "_completed", once)
    obs = progress.inspect(path, readers=readers)
    assert (obs["completed_clips"], obs["active_s"]) == (3, 72)
    assert (obs["completed_steps"], obs["executed_steps"]) == (186, 143)
    assert obs["projected_remaining_s"] == pytest.approx(3 * 72 / 143)
    assert listings == 2 and scans == 1


def test_live_listing_retry_is_bounded_and_does_not_cross_attempts(tmp_path, monkeypatch):
    path = pending(tmp_path, monkeypatch)
    data = json.loads((path / "progress.json").read_text())
    glob = type(path).glob
    listings = 0

    def changing(folder, pattern):
        nonlocal listings
        listings += 1
        assert listings <= 2
        save(path / "progress.json", data | {"active_s": 70 + listings})
        return glob(folder, pattern)

    monkeypatch.setattr(type(path), "glob", changing)
    obs = progress.inspect(path)
    assert listings == 2
    assert obs["work_fraction"] is None and "completed_steps" not in obs

    def restarted(folder, pattern):
        save(path / "progress.json", data | {"attempt": data["attempt"] + 1, "active_s": 1})
        return glob(folder, pattern)

    monkeypatch.setattr(type(path), "glob", restarted)
    obs = progress.inspect(path)
    assert obs["work_fraction"] is None and "window_sha256" not in obs


@pytest.mark.parametrize("readers", [1, 3])
def test_sealing_another_part_during_checksum_scan_preserves_the_snapshot(tmp_path, monkeypatch, readers):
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
    obs = progress.inspect(path, readers=readers)
    assert obs["completed_clips"] == 2
    assert obs["active_s"] == 70 and obs["executed_steps"] == 140
    monkeypatch.setattr(progress, "_completed", completed)
    assert progress.inspect(path, readers=readers)["completed_clips"] == 3
