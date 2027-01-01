import json
import sys
from pathlib import Path

import pytest

from mimicplayground import adapter, catalog, tracker
from mimicplayground.data import sha


def test_static_check_never_runs_adapter(tmp_path):
    script = tmp_path / "example.py"
    script.write_text("raise RuntimeError('not trusted')")
    from argparse import Namespace

    args = Namespace(
        repo=Path("."),
        python=Path(sys.executable),
        method="external",
        adapter=script,
        recipe="official",
        store=None,
        out=None,
        action="smoke",
    )
    assert tracker.check(args)["adapter_sha256"] == sha(script)
    args.method = "flashmimic-sprint-88"
    with pytest.raises(ValueError, match="budget30"):
        tracker.check(args)
    args.method = "xmimic"
    with pytest.raises(ValueError, match="built-in"):
        tracker.check(args)


def test_candidate_gaps_and_mixed_identity(tmp_path):
    roots = []
    for seed in (1, 2):
        root = tmp_path / str(seed)
        root.mkdir()
        info = {
            "method": "example",
            "seed": seed,
            "recipe": "budget30",
            "scope": catalog.BONES.scope,
            "commit": "a" * 40,
            "external_adapter_sha256": "b" * 64,
            "adapter_contract_sha256": sha(Path(adapter.__file__)),
            "budget_s": 1800,
        }
        (root / "run.json").write_text(json.dumps(info))
        roots.append(root)
    result = tracker.candidate(roots, "b" * 64)
    assert result["missing_seeds"] == [3] and not result["fixed_budget_verified"]
    assert "checkpoints.json" in result["runs"][0]["gaps"][0]
    with pytest.raises(ValueError, match="adapter"):
        tracker.candidate(roots, "d" * 64)
    info["commit"] = "d" * 40
    (root / "run.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="inconsistent"):
        tracker.candidate(roots, "b" * 64)
    info["seed"] = 0
    (root / "run.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="seed"):
        tracker.candidate(roots, "b" * 64)


def test_candidate_single_run_does_not_claim_the_formal_cohort(tmp_path, monkeypatch):
    info = {
        "method": "flashmimic-sprint-88",
        "seed": 1,
        "recipe": "official",
        "commit": "a" * 40,
        "external_adapter_sha256": "b" * 64,
        "scope": catalog.BONES.scope,
        "budget_s": 1800,
        "adapter_contract_sha256": sha(Path(adapter.__file__)),
    }
    manifest = tmp_path / "run.json"
    manifest.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="budget30"):
        tracker.candidate([tmp_path], "b" * 64)
    info["recipe"] = "budget30"
    manifest.write_text(json.dumps(info))
    monkeypatch.setattr(tracker.boards, "checkpoint_ledger", lambda *a: [{"file": "save"}])
    monkeypatch.setattr(tracker.boards, "load_runs", lambda *a: [])
    monkeypatch.setattr(
        tracker.boards, "boards", lambda *a: {"fixed_budget": [{}], "speedrun": [], "pareto": []}
    )
    monkeypatch.setattr(tracker.archive, "audit", lambda *a: {})
    for file in (
        "export.json",
        "policy.onnx",
        "policy.check.npz",
        "final/summary.json",
        "latency/summary.json",
    ):
        p = tmp_path / "eval" / "save" / file
        p.parent.mkdir(exist_ok=True, parents=True)
        p.touch()
    report = tracker.candidate([tmp_path], "b" * 64)
    assert report["supplied_runs_verified"] and not report["fixed_budget_verified"]
    assert report["missing_seeds"] == [2, 3] and report["snapshot_status"] == "not supplied"
