"""Reconstruct only exact batches from the complete, duration-ordered replay."""

import json
import sys
from pathlib import Path

import pytest
from test_witness_pairs import make_witnesses

from mimicplayground import evaluate
from mimicplayground.compare import read
from mimicplayground.data import sha
from mimicplayground.evaluate import save

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import batch_context as audit
from tools import witness_pairs

example = pytest.fixture(make_witnesses)


def test_help_lists_all_three_checks(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["batch_context", "--help"])
    with pytest.raises(SystemExit) as done:
        audit.main()
    assert done.value.code == 0
    text = capsys.readouterr().out
    assert all(key in text for key in ("--flips", "99.99%", "100%"))


def test_library_batches_preserve_neighbors_ties_and_short_last_batch():
    # The final batch costs less than the first even with two target motions.
    lengths = [9, 6, 7, 8, 4, 7, 3]
    bounds = [(i, 0, n + 1, None) for i, n in enumerate(lengths)]
    index = audit.Library(bounds, batch=3)
    groups = index.groups({0, 1, 4, 6})
    assert [[b[0] for b in group] for group in groups] == [[6], [5, 1, 4], [0, 3, 2]]
    assert bounds[0][0] == 0 and bounds[1][0] == 1
    with pytest.raises(ValueError):
        index.groups({7})
    with pytest.raises(ValueError):
        audit.Library(bounds[::-1], batch=3)


def measured(failed):
    return {"failed": failed, "steps": 4 if failed else 10, "progress": 0.4 if failed else 1.0}


def test_first_reproduced_failure_must_come_from_a_selected_motion():
    bounds = [(i, 0, 11, None) for i in range(8)]
    calls = []

    def run(batch):
        ids = tuple(b[0] for b in batch)
        calls.append(ids)
        return {i: measured(i in [1, 3, 7]) for i in ids}

    index = audit.Library(bounds, batch=2)
    observed, cost = audit.check(index, {0, 3, 5, 7}, run, stop=True)
    assert set(observed) == {0, 3} and observed[3]["failed"] and not observed[0]["failed"]
    assert cost == {"batches": 2, "clips": 4, "steps": 28}
    assert calls == [(0, 1), (2, 3)]
    observed, cost = audit.check(index, {0, 3, 5, 7}, run, stop=False)
    assert set(observed) == {0, 3, 5, 7} and cost["clips"] == 8
    with pytest.raises(ValueError):
        audit.check(index, {0}, lambda b: {0: measured(False)}, stop=True)


def test_only_earlier_saves_requiring_a_screen_can_enter_the_pass_audit():
    def point(n, complete):
        return {"failure_floor": n, "full_nominal": complete}

    rows = [point(1, False), point(1, True), point(3, False), point(0, True), point(0, False)]
    assert audit.before(rows) == (4, [1, 3])
    with pytest.raises(ValueError):
        audit.before([point(0, False), *rows])
    with pytest.raises(ValueError):
        audit.before(rows[:3])


def fake_machine(monkeypatch):
    monkeypatch.setattr(evaluate, "selection", witness_pairs.selection)
    monkeypatch.setattr(
        audit, "runtime", lambda xml: {"xml_sha256": sha(xml), "mujoco": "3.7.0", "ort": "1.15"}
    )


def test_original_screens_must_repeat_before_comparing_coscheduled_motions(example, monkeypatch):
    root, xml, small, large = example
    fake_machine(monkeypatch)
    calls = []

    def batch(job):
        _, onnx, _, bounds, profiles = job
        ids = tuple(b[0] for b in bounds)
        assert profiles == ("nominal",)
        calls.append(ids)
        if len(ids) == 5:
            return [{"id": i, "nominal": measured(i == 1)} for i in ids]
        name = "witness" if len(ids) == 2 else "witness-" + sha(large)
        return list(map(json.loads, (onnx.parent / name / "clips.jsonl").read_bytes().splitlines()))

    monkeypatch.setattr(evaluate, "_batch", batch)
    data = audit.collect([root], root, xml, flips=[small, large])
    (row,) = data["runs"]
    (record,) = row["checks"]
    assert calls == [(1, 3), (0, 1, 3, 4), (0, 1, 2, 3, 4)]
    assert record["save"] == 1 and record["tested"] == 2
    assert record["matches_smaller"] == 2 and record["matches_larger"] == 0
    assert record["target_steps"] == 14 and record["failed"] == 1
    assert record["steps"] == 44 and record["clips"] == 5
    monkeypatch.setattr(
        evaluate, "_batch", lambda job: [{"id": i, "nominal": measured(False)} for i, *_ in job[3]]
    )
    with pytest.raises(ValueError, match="repeat"):
        audit.collect([root], root, xml, flips=[small, large])


def test_do_not_accept_a_changed_environment_or_unverified_membership(example, monkeypatch):
    root, xml, small, large = example
    fake_machine(monkeypatch)
    folder = root / "eval/ckpt_000001.npz/witness"
    summary = folder / "summary.json"
    save(summary, read(summary) | {"ort": "other"})
    with pytest.raises(ValueError, match="environment"):
        audit.collect([root], root, xml, flips=[small, large])
    with pytest.raises(ValueError, match="subset"):
        audit.collect([root], root, xml, flips=[large, small])


@pytest.mark.parametrize("n,admitted", [(32, False), (33, True), (36, True), (37, False)])
def test_near_check_uses_an_exclusive_lower_and_inclusive_upper_bound(n, admitted):
    rows = {i: measured(i < n) for i in range(81)}
    assert audit._targets([({}, rows)], "near", 32) == (set(range(n)) if admitted else set())


def test_before_pass_reports_nonreplication_even_when_other_motions_fail(example, monkeypatch):
    root, xml, _, _ = example
    fake_machine(monkeypatch)
    trace = [{"full_nominal": False, "failure_floor": 3}, {"full_nominal": True, "failure_floor": 0}]
    monkeypatch.setattr(audit.boards, "nominal_trace", lambda p: trace)
    monkeypatch.setattr(
        evaluate, "_batch", lambda job: [{"id": i, "nominal": measured(i == 2)} for i, *_ in job[3]]
    )
    result = audit.collect([root], root, xml)
    (group,) = result["runs"]
    assert group["first_pass"] == 2
    (record,) = group["checks"]
    assert (record["selected"], record["tested"], record["failed"]) == (4, 4, 0)
    assert record["steps"] == 44 and record["target_steps"] == 40
    assert record["legacy"]
    assert "private-run" not in json.dumps(result)
    with pytest.raises(ValueError, match="Duplicate"):
        audit.collect([root, root], root, xml)


def test_near_check_rejects_missing_replay_and_metadata_change(example, monkeypatch):
    root, xml, small, large = example
    fake_machine(monkeypatch)
    with pytest.raises(ValueError, match="Missing earlier"):
        audit.collect([root], root, xml, near=large)
    data = root / "eval/ckpt_000001.npz/witness/summary.json"
    save(data, read(data) | {"numpy": "3"})
    monkeypatch.setattr(audit, "runtime", lambda xml: {"xml_sha256": sha(xml), "numpy": "4"})
    with pytest.raises(ValueError, match="environment"):
        audit.collect([root], root, xml, near=small)


def result(mode, name, library):
    root = Path(__file__).resolve().parents[1] / "benchmarks"
    d = read(root / "cpu_replay_v1/batch-context" / name)
    dev = read(root / "g1_dev_v1" / (library + ".json"))
    assert d["schema"] == "g1-batch-context-v1" and d["diagnostic_only"]
    assert d["batch"] == 96 and d["mode"] == mode
    assert all(d[k] == dev[k] for k in ("xml_sha256", "fixture_sha256", "protocol", "ort", "mujoco"))
    for file, digest in d["implementation"].items():
        assert sha(Path(evaluate.__file__).with_name(file)) == digest
    for row in d["runs"]:
        (match,) = [t for t in dev["runs"] if all(t[k] == row[k] for k in ("method", "seed", "recipe"))]
        assert len(match["nominal_trace"]) == row["saves"]
        for entry in row["checks"]:
            point = match["nominal_trace"][entry["save"] - 1]
            assert entry["seconds"] == point["seconds"]
            assert 0 <= entry["failed"] <= entry["tested"] <= entry["selected"]
            assert entry["clips"] <= 96 * entry["batches"]
            assert 0 < entry["target_steps"] <= entry["steps"]
    return d


def test_full_batch_includes_the_neighbors_and_reproduces_all_three_larger_screen_decisions():
    d = result("flips", "full-xm-flips.json", "full323k")
    assert d["lists"] == [16, 81]
    assert [len(r["checks"]) for r in d["runs"]] == [3, 0, 0]
    rows = d["runs"][0]["checks"]
    assert [(r["save"], r["failed"], r["target_steps"]) for r in rows] == [
        (8, 0, 1156),
        (11, 1, 892),
        (12, 0, 1156),
    ]
    assert all(r["matches_larger"] == r["tested"] == 1 and not r["matches_smaller"] for r in rows)
    assert sum(r["steps"] for r in rows) == 332664
    assert all(r["clips"] == 96 and r["batches"] == 1 and not r["legacy"] for r in rows)


def test_the_five_closest_exclusions_survive_every_natural_batch_on_full():
    data = result("near", "full-xm-near.json", "full323k")
    assert data["lists"] == [81]
    root = Path(__file__).resolve().parents[1] / "benchmarks"
    traces = read(root / "g1_dev_v1/full323k.json")["runs"]
    expected = {
        (run["seed"], i): row["failure_floor"]
        for run in traces
        if run["method"] == "xmimic" and run["recipe"] == "official" and run["seed"] in (1, 2, 3)
        for i, row in enumerate(run["nominal_trace"][:-1], 1)
        if 32 < row["failure_floor"] <= 36
    }
    assert expected == {(1, 17): 35, (3, 19): 36, (3, 20): 34, (3, 21): 35, (3, 22): 34}
    assert [row["seed"] for row in data["runs"]] == [1, 2, 3]
    checks = [(run["seed"], c) for run in data["runs"] for c in run["checks"]]
    assert len(checks) == len(expected)
    assert {(seed, c["save"]): c["selected"] for seed, c in checks} == expected
    assert all(c["failed"] == c["tested"] == c["selected"] > 32 and not c["legacy"] for _, c in checks)
    assert [sum(c[k] for _, c in checks) for k in ("failed", "batches", "clips", "steps")] == [
        174,
        148,
        14208,
        11540333,
    ]


def check_before_results(name):
    d = result("before", name, "bones129k")
    assert d["lists"] == []
    dev = read(Path(__file__).resolve().parents[1] / "benchmarks/g1_dev_v1/bones129k.json")
    rows = []
    for run in d["runs"]:
        (match,) = [t for t in dev["runs"] if all(t[k] == run[k] for k in ("method", "seed", "recipe"))]
        trace = match["nominal_trace"]
        first, pending = audit.before(trace)
        assert run["first_pass"] == first
        positions = [check["save"] for check in run["checks"]]
        # A later complete replay may have superseded the original subset.
        assert set(pending) <= set(positions)
        assert sorted(set(positions)) == positions
        assert all(0 < i < first and trace[i - 1]["failure_floor"] > 0 for i in positions)
        rows.extend(run["checks"])
    return rows


def test_batch_context_confirms_the_initial_seven_certified_first_passes():
    checks = check_before_results("bones-before.json")
    assert len(checks) == 73
    assert sum(r["selected"] for r in checks) == 6866
    assert sum(r["selected"] == 1 for r in checks) == 5
    assert all(r["legacy"] and r["clips"] == 96 and r["batches"] == 1 for r in checks)
    assert all(0 < r["tested"] == r["failed"] for r in checks)
    assert sum(r["tested"] for r in checks) == 98
    assert sum(r["steps"] for r in checks) == 1247675


def test_last_two_mimicnow_certificates_have_a_repeated_failure_at_each_earlier_subset():
    second = check_before_results("bones-mn-s2.json")
    third = check_before_results("bones-mn-s3.json")
    assert [r["save"] for r in second] == list(range(1, 24))
    assert [r["save"] for r in third] == list(range(1, 25))
    for rows, totals in [(second, [2731, 31, 305198]), (third, [2922, 29, 318964])]:
        assert all(t["legacy"] and t["clips"] == 96 and t["batches"] == 1 for t in rows)
        assert all(0 < t["tested"] == t["failed"] for t in rows)
        assert [sum(t[k] for t in rows) for k in ("selected", "failed", "steps")] == totals
    combined = [*check_before_results("bones-before.json"), *second, *third]
    assert sum(t["selected"] == 1 for t in combined) == 7
    assert len(combined) == 120 and sum(t["clips"] for t in combined) == 11520
    assert sum(t["steps"] for t in combined) == 1871837
