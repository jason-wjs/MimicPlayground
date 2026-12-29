import json
from types import SimpleNamespace

import numpy as np
import pytest

from mimicplayground import recipe_draw_replay as runner
from mimicplayground.catalog import BONES


def test_draw_offsets_change_only_rng_stream_and_leave_ids_and_references_intact(monkeypatch):
    orig = [(9, 3, 7, object()), (4, 1, 3, object())]
    seen = []

    def simulate(job, timings=None):
        xml, path, store, bounds, profiles = job
        assert (xml, path, store, profiles) == ("xml", "onnx", "store", ("dr",))
        assert [b[1:] for b in bounds] == [b[1:] for b in orig]
        seen.append([b[0] for b in bounds])
        return [{"id": i, "dr": {"mpjpe_mm": float(i)}} for i, *_ in bounds]

    monkeypatch.setattr(runner.evaluate, "_batch", simulate)
    for draw in range(4):
        rows = runner._batch(("xml", "onnx", "store", draw, orig, ("dr",)))
        assert [row["id"] for row in rows] == [9, 4]
        assert [row["dr"]["mpjpe_mm"] for row in rows] == seen[-1]
    assert seen == [[9 + draw * BONES.clips, 4 + draw * BONES.clips] for draw in range(4)]


def test_resume_checks_inputs_and_scores_and_seals_only_complete_batches(tmp_path, monkeypatch):
    # First batch is sealed, a second batch is interrupted, then the same inputs resume.
    bounds = [(i, i * 6, (i + 1) * 6, None) for i in range(97)]
    seen, limits = [], []

    def simulate(job, timings=None):
        seen.append([b[0] for b in job[-2]])
        if len(seen) == 2:
            raise InterruptedError()
        return [
            {"id": i, "dr": {"mpjpe_mm": i + 0.25, "failed": i == 1, "steps": 5, "progress": 1}}
            for i in seen[-1]
        ]

    monkeypatch.setattr(runner, "_batch", simulate)
    dest = tmp_path / "data"
    inputs = {"draw": 1, "policy": "test"}

    def run(meta=inputs):
        return runner.replay(dest, meta, ("xml", "onnx", "store"), bounds, lambda: limits.append(1))

    with pytest.raises(InterruptedError):
        run()
    assert not dest.exists()
    with pytest.raises(ValueError, match="Inputs changed"):
        run(inputs | {"draw": 2})
    result = run()
    assert list(map(len, seen)) == [96, 1, 1]
    assert result[0] == 0.25 and np.isnan(result[1]) and result[96] == 96.25
    np.testing.assert_equal(result, run())
    assert len(limits) == 3
    assert not (dest / "summary.json").exists()
    with pytest.raises(ValueError, match="inputs"):
        run(inputs | {"policy": "other"})
    (dest / "values.json").write_text("[]")
    with pytest.raises(ValueError, match="digest"):
        run()


def test_live_numpy_metric_matches_sealed_json_representation():
    value = np.array([1.0, 2.0]).mean()
    assert type(value) is np.float64
    row = {"id": 7, "dr": {"mpjpe_mm": value, "failed": False, "steps": 5, "progress": 1}}
    bound = (7, 2, 8, None)
    assert runner._measurement(row, bound) == runner._measurement(json.loads(json.dumps(row)), bound)


@pytest.mark.parametrize("missing", ["bad", True, -1, float("inf"), np.float64("nan")])
def test_invalid_mpjpe_cannot_enter_completed_results(tmp_path, monkeypatch, missing):
    def simulate(job, timings=None):
        return [{"id": 7, "dr": {"mpjpe_mm": missing, "failed": False, "steps": 5, "progress": 1}}]

    monkeypatch.setattr(runner, "_batch", simulate)
    with pytest.raises(ValueError):
        runner.replay(tmp_path / "data", {"draw": 1}, ("x", "y", "z"), [(7, 2, 8, None)], None)
    assert not (tmp_path / "data").exists()


def test_guarded_fingerprint_rejects_changed_onnx_or_newer_fixture(tmp_path):
    path = tmp_path / "final"
    path.mkdir()
    policy = tmp_path / "policy.onnx"
    checks = tmp_path / "policy.check.npz"
    policy.write_bytes(b"model")
    checks.write_bytes(b"data")
    original = {"batch": 96, "policy_sha256": runner.sha(policy)}
    # Older summaries did not record a parity-fixture digest.
    (path / "summary.json").write_text(json.dumps(original))
    a = runner.fingerprint(path)
    assert a["check_sha256"] == runner.sha(checks)
    (path / "summary.json").write_text(json.dumps(original | a))
    checks.write_bytes(b"other")
    with pytest.raises(ValueError, match="fixture"):
        runner.fingerprint(path)
    checks.write_bytes(b"data")
    policy.write_bytes(b"another")
    with pytest.raises(ValueError, match="policy"):
        runner.fingerprint(path)


def test_replay_restores_matched_order_excludes_repeat_and_never_publishes_private_ids(tmp_path, monkeypatch):
    xml = tmp_path / "robot.xml"
    xml.write_text("robot")
    manifest = {
        "xml_sha256": runner.sha(xml),
        "mujoco": runner.evaluate.mujoco.__version__,
        "ort": runner.evaluate.onnxruntime.__version__,
    }
    args = SimpleNamespace(
        xml=xml,
        method="test",
        store=tmp_path / "store",
        private=tmp_path / "private",
        replays=[tmp_path / str(k) / "final" for k in range(6)],
        consistency=tmp_path / "consistency.json",
    )
    for path in args.replays:
        path.mkdir(parents=True)
        (path / "summary.json").write_text("{}")
    consistency = {
        "schema": runner.recipe_consistency.SCHEMA,
        "scope": BONES.scope,
        "method": args.method,
        "policies_sha256": "x",
        "profiles": {"dr": {"patterns": {"WWW": 2, "TTT": 2}, "minimum_mm": {"5": [0, 2]}}},
    }
    args.consistency.write_text(json.dumps(consistency))
    steps = np.array([5, 8, 8, 5])
    bounds = [(i, 0, int(n) + 1, None) for i, n in enumerate(steps)]
    monkeypatch.setattr(runner.recipe_strata, "references", lambda *_: (bounds, steps, np.ones(4)))
    monkeypatch.setattr(runner.recipe_consistency, "_policies", lambda *_: ([(manifest,)] * 6, "x"))
    monkeypatch.setattr(runner, "await_memory", lambda *a, **kw: None)
    monkeypatch.setattr(runner, "fingerprint", lambda p: {"test": p.parent.name})

    def measured(paths, _):
        m = np.zeros((4, 2))
        if int(paths[0].parent.name) % 2:
            m[[0, 1], 0] = 6
        return [({"dr": m}, {"dr": np.zeros(4, dtype=bool)})]

    def simulate(job, _):
        _, onnx, _, draw, selected, _ = job
        assert [b[0] for b in selected] == [1, 2, 0, 3]
        cases = ((0, 1), (0, 1, 3), (0, 3), (0,))[draw]
        return [
            {
                "id": i,
                "dr": {
                    "mpjpe_mm": 6 * (i in cases) * (int(onnx.parent.name) % 2),
                    "progress": 1,
                    "steps": hi - 1,
                    "failed": False,
                },
            }
            for i, _, hi, _ in selected
        ]

    monkeypatch.setattr(runner.final_pairs, "measure", measured)
    monkeypatch.setattr(runner, "_batch", simulate)
    report = runner.collect(args, {})
    assert report["repeat"]["exact"] == 24
    assert report["sample"]["pairs"] == 2
    assert report["sample"]["steps_per_policy"] == 26
    assert report["cases"]["patterns"] == {"YYY": 1, "YNN": 1}
    assert report["controls"]["patterns"] == {"YYN": 1, "NNN": 1}
    assert report["paired"] == [[1, 0, 0], [0, 1, 0], [0, 0, 0]]
    assert str(tmp_path) not in json.dumps(report)
    assert len(list(args.private.glob("draw-*/policy-*/values.json"))) == 24
    monkeypatch.setattr(runner, "_batch", lambda *_: pytest.fail("unexpected replay"))
    assert report == runner.collect(args, {})
    consistency["profiles"]["dr"]["minimum_mm"]["5"][1] = 1
    args.consistency.write_text(json.dumps(consistency))
    with pytest.raises(ValueError, match="population"):
        runner.collect(args, {})
