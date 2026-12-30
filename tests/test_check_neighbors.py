"""Check the same failing motion alone and with all of its original neighbors."""

import json
from dataclasses import replace
from pathlib import Path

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


def test_neighbor_check_covers_all_bones_final_policies():
    root = Path(__file__).resolve().parents[1] / "benchmarks"
    data = read(root / "cpu_replay_v1/batch-context/bones-neighbors.json")
    assert data["schema"] == "g1-neighbor-replay-v1" and data["diagnostic_only"] is True
    runs = {(r["recipe"], r["method"], r["seed"]): r for r in data["runs"]}
    assert len(runs) == len(data["runs"]) == 24
    selected = []
    for recipe in ("official", "budget30"):
        directory = root / f"{recipe}_g1_v1"
        manifest = read(directory / "comparison/dataset_manifest.json")
        for key in ("protocol", "fixture_sha256", "xml_sha256", "ort", "mujoco"):
            assert data[key] == manifest[key]
        for final in read(directory / "comparison.json")["fixed_budget"]:
            row = runs.pop((recipe, final["method"], final["seed"]))
            source = manifest["runs"][final["run"]]
            assert all(row[k] == source[k] for k in ("checkpoint_sha256", "policy_sha256"))
            assert row["full_failed"] == final["failed"]
            if not final["failed"]:
                assert {"alone", "together", "target"}.isdisjoint(row)
                continue
            selected.append(row)
            for key in ("alone", "together", "target"):
                test = row[key]
                n = row["replayed"] if key == "together" else 1
                assert sum(test[k] for k in ("both_failed", "both_passed", "full_only", "subset_only")) == n
                assert test["outside_failed"] + test["both_failed"] + test["full_only"] == final["failed"]
                assert 0 <= test["step_changes"] <= test["changed"] <= n
    assert not runs and len(selected) == 17
    assert sum(bool(r["missing_metadata"]) for r in selected) == 11
    assert all(r["alone"]["both_failed"] == r["target"]["both_failed"] == 1 for r in selected)
    assert sum(r["alone"]["step_changes"] for r in selected) == 0
    assert sum(r["alone"]["changed"] for r in selected) == 7
    assert max(r["alone"]["max_mpjpe_delta_mm"] for r in selected) == pytest.approx(1.21728e-5, rel=1e-5)
    assert all(r["batch"] == r["replayed"] == 96 for r in selected)
    assert sum(r["together"]["both_failed"] for r in selected) == 19
    for key in ("target", "together"):
        for r in selected:
            sample = r[key]
            assert sample["changed"] == sample["max_mpjpe_delta_mm"] == sample["max_root_delta_cm"] == 0
            assert sample["full_only"] == sample["subset_only"] == 0
