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
