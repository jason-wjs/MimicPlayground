"""Check the same failing motion alone and with all of its original neighbors."""

import json
from dataclasses import replace

import pytest
from test_witness_pairs import make_witnesses

from mimicplayground import boards, compare, evaluate, nominations, score
from mimicplayground.catalog import BONES
from mimicplayground.compare import read
from mimicplayground.data import sha
from mimicplayground.sim import PROFILES
from tools import check_neighbors

example = pytest.fixture(make_witnesses)


def value(i, single=False):
    return {
        "steps": 4 if i in (1, 3) else 10,
        "failed": i in (1, 3),
        "progress": 0.4 if i in (1, 3) else 1.0,
        "saturation": 0,
        "contact_pairs": 0,
        "foot_slide_cm_s": None,
        "mpjpe_mm": 10 + i + 0.25 * single,
        "root_xy_cm": 1.0,
    }


@pytest.mark.parametrize("perfect", [False, True])
def test_replay_uses_temporaries_and_measures_all_the_neighbors(example, monkeypatch, perfect):
    run, xml, small, _ = example
    identity = read(small)["identity"]
    bounds = [(i, i * 11, i * 11 + 11, None) for i in range(5)]
    folder = run / "eval" / "ckpt_000004.npz"

    def measured(i):
        return value(i) if not perfect else value(i) | {"failed": False, "steps": 10, "progress": 1.0}

    full = identity | {
        "batch": 2,
        "count": 5,
        "mujoco": "3.7.0",
        "ort": "1.15",
        "policy_sha256": sha(folder / "policy.onnx"),
        "xml_sha256": sha(xml),
        "profiles": {k: evaluate.aggregate([measured(i) for i in range(5)]) for k in PROFILES},
    }
    (folder / "final").mkdir()
    evaluate.save(folder / "final/summary.json", full)
    (folder / "final/clips.jsonl").write_text(
        "".join(json.dumps({"id": i, **{k: measured(i) for k in PROFILES}}) + "\n" for i in range(5))
    )
    spec = replace(BONES, clips=5, frames=55)

    def selection(*_):
        return identity, bounds.copy()

    calls = []

    def simulate(policy, xml, pending, *args, prepared, **kw):
        data, chosen = prepared
        ids = [b[0] for b in chosen]
        calls.append(ids)
        rows = [{"id": i, "nominal": value(i, len(ids) == 1)} for i in ids]
        result = (
            full
            | data
            | {
                "count": len(ids),
                "batch": len(ids),
                "profiles": {"nominal": evaluate.aggregate([r["nominal"] for r in rows])},
            }
        )
        pending.mkdir()
        (pending / "clips.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        evaluate.save(pending / "summary.json", result)
        return result

    monkeypatch.setattr(nominations, "selection", selection)
    monkeypatch.setattr(evaluate, "selection", selection)
    monkeypatch.setattr(boards, "for_evidence", lambda *_: spec)
    monkeypatch.setattr(compare, "for_evidence", lambda *_: spec)
    monkeypatch.setattr(score, "evaluate", simulate)
    monkeypatch.setattr(
        check_neighbors, "runtime", lambda xml: {"xml_sha256": sha(xml), "mujoco": "3.7.0", "ort": "1.15"}
    )

    def files():
        return {str(p.relative_to(run)): sha(p) for p in run.rglob("*") if p.is_file()}

    before = files()
    result = check_neighbors.collect([run], run, xml)
    assert before == files()
    assert result["diagnostic_only"] is True
    assert all(k not in json.dumps(result) for k in (str(run), "target_ids", "ckpt_"))
    (row,) = result["runs"]
    if perfect:
        assert not calls and row["full_failed"] == 0 and "alone" not in row
        return
    assert calls == [[1], [0, 1]]
    assert row["alone"]["changed"] == 1 and row["alone"]["max_mpjpe_delta_mm"] == 0.25
    assert row["together"]["changed"] == row["target"]["changed"] == 0
    assert row["together"]["both_passed"] == row["target"]["both_failed"] == 1
    assert row["together"]["both_failed"] == row["alone"]["both_failed"] == 1
    assert row["full_failed"] == 2 and row["batch"] == row["replayed"] == 2
    assert row["missing_metadata"] == ["check_sha256", "implementation", "numpy"]
