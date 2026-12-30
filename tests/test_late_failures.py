"""Duration-matched neighbors stay together across the saved training history."""

import json

import pytest
from test_witness_pairs import make_witnesses

from mimicplayground import boards, evaluate
from mimicplayground.compare import read
from mimicplayground.data import sha
from tools import batch_context, late_failures

example = pytest.fixture(make_witnesses)


def test_repeated_losses_only_count_once_toward_ever_recovering():
    failures = [set(), {2, 3}, {3, 4}, {2, 4}, {3}, {2, 3, 4}]
    summary, changes = late_failures.history({2, 3, 4}, failures)
    assert summary == {"ever_failed": 3, "ever_recovered": 3, "failed_saves": [0, 0, 0, 2, 1, 0, 0]}
    assert [p["failed"] for p in changes] == [0, 2, 2, 2, 1, 3]
    assert [p["lost"] for p in changes] == [0, 2, 1, 1, 1, 2]
    assert [p["recovered"] for p in changes] == [0, 0, 1, 1, 2, 0]
    assert [p["first_failure"] for p in changes] == [0, 2, 1, 0, 0, 0]
    assert [p["suffix_start"] for p in changes] == [0, 0, 0, 0, 1, 2]
    assert '"id"' not in json.dumps([summary, changes])


def test_initial_failure_in_a_replica_is_not_a_new_loss():
    summary, changes = late_failures.history({0, 1, 2}, [{1, 2}, {1}, {1}])
    assert summary == {"ever_failed": 2, "ever_recovered": 1, "failed_saves": [1, 1, 0, 1]}
    assert changes[0] == {"failed": 2, "lost": 0, "recovered": 0, "first_failure": 2, "suffix_start": 1}
    with pytest.raises(ValueError, match="selected"):
        late_failures.history({1}, [{0}])


def test_reuse_whole_replays_and_simulate_only_the_missing_intermediate_batches(example, monkeypatch):
    run, xml, small, _ = example
    identity = read(small)["identity"]
    bounds = [(i, i * 11, i * 11 + 11, None) for i in range(5)]

    def select(*_):
        return identity, bounds

    def trace(*_, **kwargs):
        return [
            {"full_nominal": i in (2, 4), "failure_floor": {1: 2, 2: 0, 3: 0, 4: 2}[i]} for i in range(1, 5)
        ]

    env = {"xml_sha256": sha(xml), "mujoco": "3.7.0", "ort": "1.15"}

    def profile(failed):
        return {"failed": failed, "steps": 3 if failed else 10, "progress": 0.3 if failed else 1.0}

    for i, name in ((2, "nominal"), (4, "final")):
        stage = run / "eval" / f"ckpt_{i:06}.npz" / name
        stage.mkdir()
        (stage / "summary.json").write_text("{}")

    def evidence(folder, stage, ck, info):
        assert stage in ("final", "nominal")
        rows = {i: {"nominal": profile(stage == "final" and i in (1, 4))} for i in range(5)}
        return (identity | env | {"batch": 2, "policy_sha256": sha(folder / "policy.onnx")}, rows)

    calls = []

    def batch(xml, onnx, store, group):
        assert onnx.parent.name == "ckpt_000003.npz"
        calls.append([b[0] for b in group])
        return {b[0]: profile(b[0] in (0, 4)) for b in group}

    monkeypatch.setattr(boards, "replay_evidence", evidence)
    monkeypatch.setattr(boards, "nominal_trace", trace)
    monkeypatch.setattr(batch_context, "runtime", lambda _: env)
    monkeypatch.setattr(batch_context, "_simulate", batch)
    monkeypatch.setattr(evaluate, "selection", select)
    data = late_failures.collect(run, [run], run, xml)
    assert data["diagnostic_only"] and data["targets"] == 2
    assert calls == [[4], [0, 1]]
    (row,) = data["runs"]
    assert [x["save"] for x in row["timeline"]] == [2, 3, 4]
    assert [x["failed"] for x in row["timeline"]] == [0, 1, 2]
    assert [x["stage"] for x in row["timeline"]] == ["nominal", "batch", "final"]
    assert (row["clips"], row["steps"]) == (3, 16)
    assert row["ever_recovered"] == 0
    assert not any(s in json.dumps(data) for s in ('"ids"', "ckpt_", "private-run"))
    with pytest.raises(ValueError, match="distinct"):
        late_failures.collect(run, [run, run], run, xml)
    with monkeypatch.context() as patch:
        patch.setattr(boards, "nominal_trace", lambda *_: [{"full_nominal": False, "failure_floor": 0}])
        with pytest.raises(ValueError, match="first complete pass"):
            late_failures.collect(run, [run], run, xml)
    with monkeypatch.context() as patch:
        patch.setattr(batch_context, "runtime", lambda _: env | {"mujoco": "different"})
        with pytest.raises(ValueError, match="Incompatible"):
            late_failures.collect(run, [run], run, xml)
    (run / "weights" / "ckpt_000003.npz").write_bytes(b"new")
    with pytest.raises(ValueError, match="checkpoint"):
        late_failures.collect(run, [run], run, xml)
