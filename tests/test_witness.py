"""A witnessed failure rules out a coverage claim. Passing this subset cannot certify one."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from mimicplayground import boards, replay_queue, score
from mimicplayground.data import sha
from mimicplayground.evaluate import save


def source(tmp_path, monkeypatch, split="dev"):
    xml = tmp_path / "robot.xml"
    xml.write_text("xml")
    profiles = score.STAGES[split][1]
    base = {
        "scope": "subset",
        "protocol": "boneseed-g1-h100-v1",
        "states": "abc",
        "revision": "x",
        "init": "p_init",
        "fixture_sha256": "y",
        "ids_sha256": "z",
        "split": split,
    }
    bounds = [(i, 12 * i, 12 * i + 8, np.array([i])) for i in [50, 21, 163, 2, 5]]
    d = base | {"xml_sha256": sha(xml), "policy_sha256": "a" * 64, "profiles": dict.fromkeys(profiles)}
    rows = {
        i: {p: {"failed": i in (2, 21) if p == "nominal" else True} for p in profiles} for i, *_ in bounds
    }
    monkeypatch.setattr(score, "replay", lambda _: (d, rows))

    def select(store, name, raw):
        assert store == tmp_path and not raw and name == split
        return base.copy(), list(bounds)

    return xml, d, rows, select


@pytest.mark.parametrize("split", ["quick", "dev", "screen"])
def test_witness_uses_only_well_formed_nominal_failures_preserving_global_ids(tmp_path, monkeypatch, split):
    xml, d, _, select = source(tmp_path, monkeypatch, split)
    data, bounds = score.witness_selection(tmp_path, tmp_path, xml, select)
    assert [b[0] for b in bounds] == [2, 21]
    assert [b[3][0] for b in bounds] == [2, 21]
    assert data["witness_split"] == split
    assert data["scope"] == "subset" and data["split"] == "witness"
    assert data["ids_sha256"] == hashlib.sha256(np.array([2, 21], "<i8").tobytes()).hexdigest()
    assert data["baseline_sha256"] == d["policy_sha256"]


@pytest.mark.parametrize(
    "change", ["scope", "ids", "xml", "fixture", "split", "raw", "success", "profile", "empty"]
)
def test_invalid_nominations_are_rejected(tmp_path, monkeypatch, change):
    xml, d, rows, select = source(tmp_path, monkeypatch)
    if change == "ids":
        rows[500] = rows.pop(50)
    if change == "xml":
        xml.write_text("changed")
    if change == "scope":
        d["scope"] = "bones129k"
    if change == "raw":
        d["init"] = "raw"
    if change == "fixture":
        d["fixture_sha256"] = "wrong"
    if change == "split":
        d["split"] = "tail"
    if change == "success":
        for p in rows.values():
            p["nominal"]["failed"] = False
    if change == "profile":
        del d["profiles"]["nominal"]
    if change == "empty":
        rows.clear()
    with pytest.raises(ValueError):
        score.witness_selection(tmp_path, tmp_path, xml, select)


def test_witnesses_only_remove_earlier_impossible_saves():
    rows = [{"seconds": 2, "full": False, "failed": 1}, {"seconds": 4, "full": True, "failed": 0}]
    assert boards.milestone(rows, 0)["seconds"] == 4
    assert boards.milestone(rows, 1)["status"] == "unresolved"
    assert boards.milestone(rows[:1], 0)["status"] == "not_reached"
    assert boards.milestone(rows[:1], 1)["seconds"] is None


def test_witness_needs_a_source_before_submission():
    args = SimpleNamespace(stage="witness", batch=96, reuse_nominal=False, failures_from=None)
    with pytest.raises(ValueError, match="baseline"):
        replay_queue.add(args)


@pytest.mark.parametrize("change", ["valid", "selection", "source", "full", "missing"])
def test_board_checks_witness_scope_and_clip_digest(tmp_path, monkeypatch, change):
    xml, base, _, select = source(tmp_path, monkeypatch)
    data, bounds = score.witness_selection(tmp_path, tmp_path, xml, select)
    d = data | {"count": len(bounds), "policy_sha256": sha(xml), "profiles": {"nominal": {"failed": 1}}}
    clips = {b[0]: {} for b in bounds}
    monkeypatch.setattr(boards, "replay", lambda _: (d, clips))
    monkeypatch.setattr(boards, "verified_digest", lambda *_: sha(xml))
    info = base | {"scope": "bones129k"}
    if change == "valid":
        assert boards.evidence(tmp_path, "witness", {}, info) == d
        return
    if change == "selection":
        d["ids_sha256"] = "x"
    if change == "source":
        d["witness_split"] = "tail"
    if change == "full":
        d["scope"] = "bones129k"
    if change == "missing":
        del d["witness_split"]
    with pytest.raises(ValueError):
        boards.evidence(tmp_path, "witness", {}, info)


def test_evidence_hashes_policy_once_and_rechecks_on_the_next_call(tmp_path, monkeypatch):
    xml, base, _, select = source(tmp_path, monkeypatch)
    data, bounds = score.witness_selection(tmp_path, tmp_path, xml, select)
    policy = tmp_path / "policy.onnx"
    check = tmp_path / "policy.check.npz"
    policy.write_bytes(b"policy")
    check.write_bytes(b"checks")
    ck = {"seconds": 2.0, "file": "ckpt_000001.pt", "sha256": "1" * 64}
    save(tmp_path / "export.json", ck | {"policy_sha256": sha(policy), "check_sha256": sha(check)})
    d = data | {"count": len(bounds), "policy_sha256": sha(policy), "profiles": {"nominal": {"failed": 1}}}
    monkeypatch.setattr(boards, "replay", lambda _: (d, {b[0]: {} for b in bounds}))
    info = base | {"scope": "bones129k"}
    reads = []

    def measured(path):
        reads.append(path)
        return sha(path)

    monkeypatch.setattr(boards, "sha", measured)
    monkeypatch.setattr(score, "sha", measured)
    assert boards.evidence(tmp_path, "witness", ck, info) == d
    assert reads.count(policy) == reads.count(check) == 1
    d["policy_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="evidence"):
        boards.evidence(tmp_path, "witness", ck, info)
    d["policy_sha256"] = sha(policy)
    policy.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Export"):
        boards.evidence(tmp_path, "witness", ck, info)


def test_additional_witness_is_bound_to_its_private_list(tmp_path, monkeypatch):
    xml, base, _, select = source(tmp_path, monkeypatch)
    data, bounds = score.witness_selection(tmp_path, tmp_path, xml, select)
    d = data | {
        "count": len(bounds),
        "policy_sha256": sha(xml),
        "profiles": {"nominal": {"failed": 1}},
        "witness_split": "candidates",
        "nomination_sha256": "d" * 64,
    }
    monkeypatch.setattr(boards, "replay", lambda _: (d, {b[0]: {} for b in bounds}))
    monkeypatch.setattr(boards, "verified_digest", lambda *_: sha(xml))
    info = base | {"scope": "bones129k"}
    stage = "witness-" + "d" * 64
    assert boards.evidence(tmp_path, stage, {}, info) == d
    for bad in ["witness-other", "witness-" + "e" * 64, "witness-"]:
        with pytest.raises(ValueError, match="witness"):
            boards.evidence(tmp_path, bad, {}, info)
    d["witness_split"] = "dev"
    with pytest.raises(ValueError, match="witness"):
        boards.evidence(tmp_path, stage, {}, info)


def _saves(run, monkeypatch, states):
    save(
        run / "run.json",
        {
            "scope": "bones129k",
            "protocol": "boneseed-g1-h100-v1",
            "status": "completed",
            "budget_s": 1800,
            "method": "xmimic",
            "recipe": "official",
            "seed": 1,
            "gpu": "H100",
        },
    )
    (run / "weights").mkdir()
    ledger = []
    for i, measurements in enumerate(states, 1):
        name = f"ckpt_{i:06d}.npz"
        (run / "weights" / name).write_bytes(b"checkpoint")
        ledger.append({"seconds": float(i), "file": name, "sha256": sha(run / "weights" / name)})
        for stage in measurements:
            target = run / "eval" / name / stage
            target.mkdir(parents=True)
            save(target / "summary.json", {})
    save(run / "checkpoints.json", ledger)

    def verified(folder, stage, ck, info):
        n = states[int(ck["seconds"]) - 1][stage]
        return {"count": 129514 if stage == "nominal" else 8, "profiles": {"nominal": {"failed": n}}}

    monkeypatch.setattr(boards, "evidence", verified)


def test_nominal_trace_keeps_only_times_failure_floors_and_complete_flags(tmp_path, monkeypatch):
    _saves(tmp_path, monkeypatch, [{"witness": 1, "dev": 2}, {}, {"nominal": 0}, {"witness": 1}])
    trace = boards.nominal_trace(tmp_path)
    assert trace == [
        {"seconds": 1, "failure_floor": 2, "full_nominal": False},
        {"seconds": 2, "failure_floor": 0, "full_nominal": False},
        {"seconds": 3, "failure_floor": 0, "full_nominal": True},
        {"seconds": 4, "failure_floor": 1, "full_nominal": False},
    ]
    assert boards.trace_levels(trace, "bones129k") == boards.coverage(tmp_path)["milestones"]
    with pytest.raises(ValueError, match="Incompatible"):
        boards.nominal_trace(tmp_path, reference={"mujoco": "different"})


def test_coverage_audit_exposes_outstanding_saves_without_enabling_a_ranking(tmp_path, monkeypatch):
    _saves(tmp_path, monkeypatch, [{"witness": 1, "dev": 2}, {}, {"nominal": 0}, {"witness": 1}])
    result = boards.coverage(tmp_path)
    assert result["diagnostic_only"] and result["saves"] == 4 and result["full_nominal"] == 1
    mark = result["milestones"]["100"]
    assert mark["status"] == "unresolved" and mark["observed_s"] == 3 and mark["seconds"] is None
    assert mark["next_save_s"] == 2 and mark["ruled_out"] == 1 and mark["unresolved"] == 1
    assert result["milestones"]["99.99"]["unresolved"] == 2
    assert str(tmp_path) not in str(result)
    with pytest.raises(ValueError, match="full three-profile"):
        list(boards.load_runs([tmp_path], False))


def test_trace_and_costs_use_a_single_verified_read_of_each_save(tmp_path, monkeypatch):
    _saves(tmp_path, monkeypatch, [{"witness": 2}, {}, {"nominal": 0}, {"witness": 1}])
    previous = boards.nominal_trace(tmp_path)
    fingerprint, verify = boards.sha, boards.evidence
    called = []

    def digest(path):
        if path.parent.name == "weights":
            called.append(path.name)
        return fingerprint(path)

    def timed(*args):
        d = verify(*args)
        d["profiles"]["nominal"]["steps"] = 90
        return d | {"replay_s": 4.11, "workers": 1}

    monkeypatch.setattr(boards, "sha", digest)
    monkeypatch.setattr(boards, "evidence", timed)
    combined = boards.coverage(tmp_path, costs=True, trace=True)
    assert len(set(called)) == len(called) == 4
    assert combined.pop("nominal_trace") == previous
    assert combined == boards.coverage(tmp_path, costs=True)
    assert "ckpt_" not in json.dumps(combined)
    with pytest.raises(ValueError, match="Incompatible"):
        boards.coverage(tmp_path, costs=True, trace=True, reference={"ort": "wrong"})


def test_coverage_audit_distinguishes_no_pass_from_no_measurements(tmp_path, monkeypatch):
    _saves(tmp_path, monkeypatch, [{"witness": 1}, {"dev": 6}])
    data = boards.coverage(tmp_path)
    mark = data["milestones"]["100"]
    assert mark["status"] == "not_reached" and mark["next_save_s"] is None and mark["ruled_out"] == 2
    assert data["milestones"]["99.99"]["status"] == "unresolved"
    (tmp_path / "weights/ckpt_000001.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        boards.coverage(tmp_path)


def test_subset_costs_only_credit_unique_exclusions_before_observed_passes(tmp_path, monkeypatch):
    states = [
        {"witness": 3, "dev": 2},
        {"witness": 2},
        {"witness": 0},
        {"screen": 13},
        {"nominal": 0},
        {"witness": 1},
    ]
    _saves(tmp_path, monkeypatch, states)
    verify = boards.evidence

    def timed(*args):
        d = verify(*args)
        d["profiles"]["nominal"]["steps"] = d["count"] * 120
        d["profiles"]["nominal"]["mpjpe_mm"] = 14
        if args[1] == "dev":
            d["profiles"].update(dr={"steps": 55}, delay20={"steps": 19})
        return d | {"replay_s": 3.25, "workers": 1}

    monkeypatch.setattr(boards, "evidence", timed)
    original = boards.coverage(tmp_path)
    measured = boards.coverage(tmp_path, costs=True)
    assert measured["milestones"] == original["milestones"]
    assert "subset_costs" not in original
    costs = measured["subset_costs"]
    assert set(costs) == {"witness", "dev", "screen"}
    assert costs["witness"] == {
        "saves": 4,
        "clip_replays": 32,
        "steps": 3840,
        "replay_s": 13,
        "min_workers": 1,
        "max_workers": 1,
        "unique_exclusions": {"99": 0, "99.9": 0, "99.99": 0, "100": 1},
    }
    assert costs["screen"]["unique_exclusions"]["99.99"] == 1
    assert costs["dev"]["unique_exclusions"]["100"] == 0
    assert costs["dev"]["clip_replays"] == 24 and costs["dev"]["steps"] == 1034
    assert str(tmp_path) not in str(costs)


def test_repeated_witness_costs_count_work_but_not_overlapping_failures_twice(tmp_path, monkeypatch):
    second, third = ["witness-" + c * 64 for c in "bc"]
    states = [{"witness": 0, second: 3, third: 2}, {"witness": 0, second: 0}, {"witness": 1}]
    _saves(tmp_path, monkeypatch, states)
    verify = boards.evidence

    def timed(*args):
        d = verify(*args)
        d["profiles"]["nominal"]["steps"] = 80
        return d | {"replay_s": 2.5, "workers": 3 if args[1] == third else 1}

    monkeypatch.setattr(boards, "evidence", timed)
    assert [r["failure_floor"] for r in boards.nominal_trace(tmp_path)] == [3, 0, 1]
    assert boards.unresolved(tmp_path, "100") == (["ckpt_000002.npz"], 0)
    data = boards.coverage(tmp_path, costs=True)
    assert data["milestones"] == boards.coverage(tmp_path)["milestones"]
    assert data["subset_costs"]["witness"] == {
        "saves": 3,
        "replays": 6,
        "clip_replays": 48,
        "steps": 480,
        "replay_s": 15,
        "min_workers": 1,
        "max_workers": 3,
        "unique_exclusions": {"99": 0, "99.9": 0, "99.99": 0, "100": 2},
    }
    assert second not in str(data)


@pytest.mark.parametrize("field,value", [("replay_s", float("nan")), ("replay_s", -1), ("workers", False)])
def test_subset_cost_audit_rejects_bad_timing(tmp_path, monkeypatch, field, value):
    _saves(tmp_path, monkeypatch, [{"quick": 2}])
    verify = boards.evidence

    def timed(*args):
        d = verify(*args)
        d["profiles"]["nominal"]["steps"] = 100
        return d | {"replay_s": 3.25, "workers": 1} | {field: value}

    monkeypatch.setattr(boards, "evidence", timed)
    with pytest.raises(ValueError, match="cost"):
        boards.coverage(tmp_path, costs=True)


def test_a_first_full_pass_ignores_missing_later_observations(tmp_path, monkeypatch):
    _saves(tmp_path, monkeypatch, [{"witness": 1}, {"nominal": 0}, {}])
    mark = boards.coverage(tmp_path)["milestones"]["100"]
    assert mark["status"] == "certified" and mark["seconds"] == 2
    assert mark["ruled_out"] == 1 and mark["unresolved"] == 0


def test_filter_checks_evidence_again_when_a_later_job_starts(tmp_path, monkeypatch):
    states = [{"witness": 1}, {"quick": 0}, {}, {"nominal": 0}, {}]
    _saves(tmp_path, monkeypatch, states)
    pending, allowed = boards.unresolved(tmp_path, "100")
    assert pending == ["ckpt_000002.npz", "ckpt_000003.npz"]
    assert allowed == 0
    states[1]["quick"] = 1
    assert boards.unresolved(tmp_path, "100")[0] == ["ckpt_000003.npz"]
    assert boards.unresolved(tmp_path, "99.99") == (
        ["ckpt_000001.npz", "ckpt_000002.npz", "ckpt_000003.npz"],
        12,
    )
    (tmp_path / "weights/ckpt_000004.npz").write_bytes(b"broken")
    with pytest.raises(ValueError, match="digest"):
        boards.unresolved(tmp_path, "100")


@pytest.mark.parametrize("stage", ["quick", "nominal"])
def test_filtered_replay_stops_only_at_an_actual_full_pass(tmp_path, monkeypatch, stage):
    states = [{"witness": 2}, {}, {}, {}, {}]
    _saves(tmp_path, monkeypatch, states)
    info = boards.read(tmp_path / "run.json")
    identity = {"protocol": info["protocol"], "states": "a", "revision": "b", "fixture_sha256": "c"}
    save(tmp_path / "run.json", info | identity)
    calls = []

    def evaluate(policy, *args, **kwargs):
        calls.append(policy.parent.name)
        failed = int(len(calls) == 1)
        return {"states": "a", "profiles": {"nominal": {"failed": failed}}}

    monkeypatch.setattr(score, "evaluate", evaluate)
    monkeypatch.setattr(score, "policy_for", lambda a, i, r: tmp_path / r["file"] / "policy.onnx")
    args = SimpleNamespace(
        run=tmp_path,
        stage=stage,
        store=tmp_path,
        select=["all"],
        xml=tmp_path,
        selection=lambda *a: (identity, []),
        batch=96,
        workers=1,
        resume=True,
        unresolved="100",
    )
    result = score.score_run(args)
    assert result["scored"] == len(calls)
    assert calls == [f"ckpt_{i:06d}.npz" for i in range(2, 4 if stage == "nominal" else 6)]
    args.select = ["ckpt_000001.npz"]
    assert score.score_run(args)["scored"] == 0
    args.select = ["not_a_save"]
    with pytest.raises(ValueError, match="Unknown"):
        score.score_run(args)
