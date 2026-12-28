"""Dataset boundaries are part of the public measurement protocol."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mimicplayground import boards, compare, data, evaluate, score, train


def test_frozen_and_scaled_protocols():
    from mimicplayground.catalog import BONES, FULL, for_scope

    assert BONES.protocol == evaluate.PROTOCOL == compare.RULES["protocol"]
    assert BONES.milestones == compare.RULES["milestones"]
    assert FULL.milestones == {"99": 3234, "99.9": 323, "99.99": 32, "100": 0}
    assert (FULL.clips, FULL.frames) == (323439, 216506882)
    assert for_scope("full323k") is FULL
    with pytest.raises(ValueError, match="scope"):
        for_scope("subset")
    result = boards.boards(
        [
            [
                {
                    "scope": FULL.scope,
                    "count": FULL.clips,
                    "seconds": 9,
                    "failed": 3000,
                    "run": "a",
                    "method": "a",
                    "seed": 1,
                    "mpjpe_mm": 12,
                }
            ]
        ]
    )
    assert result["speedrun"][0]["milestones"]["99"]["seconds"] == 9
    assert result["speedrun"][0]["milestones"]["99.9"]["status"] == "not_reached"


def test_full_dispatch_keeps_its_own_validator(tmp_path, monkeypatch):
    full = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "mimicplayground.full", full)

    (tmp_path / "library.json").write_text(json.dumps({"dataset": "mimicplayground/full323k"}))
    monkeypatch.setattr(full, "library", lambda root, *, verify: (root, verify), raising=False)
    assert data.library(tmp_path) == (tmp_path, True)
    assert data.library(tmp_path, verify=False) == (tmp_path, False)


def test_screen_uses_full_identity_and_validates_indices(tmp_path, monkeypatch):
    from mimicplayground.catalog import FULL

    meta = {
        "dataset": FULL.dataset,
        "revision": FULL.revision,
        "states_sha256": "test",
        "names_sha256": "x",
        "index_sha256": "y",
        "motions": [{"start": 2, "end_inclusive": 4}] * FULL.clips,
    }
    monkeypatch.setattr(evaluate, "library", lambda root: (meta, None))
    initial = np.zeros((FULL.clips, 29), dtype=np.float32)
    np.savez_compressed(
        tmp_path / "evaluation.npz",
        initial=initial,
        states="test",
        ids=np.arange(FULL.clips - 4096, FULL.clips),
        changed=np.array([-1, 0]),
    )
    identity, bounds = evaluate.selection(tmp_path, "quick", False)
    assert identity["scope"] == "subset"
    assert identity["protocol"] == FULL.protocol
    assert len(bounds) == 32 and bounds[0][0] == FULL.clips - 4096
    with pytest.raises(ValueError, match="fixture"):
        evaluate.selection(tmp_path, "changed", False)


@pytest.mark.parametrize(
    "scope,protocol",
    [
        ("bones129k", "full323k-g1-h100-v1"),
        ("full323k", "boneseed-g1-h100-v1"),
        ("other", "boneseed-g1-h100-v1"),
    ],
)
def test_scope_cannot_be_promoted_or_mixed(scope, protocol, tmp_path):
    evaluate.save(
        tmp_path / "run.json",
        {"scope": scope, "protocol": protocol, "status": "completed", "budget_s": 1800, "gpu": "NVIDIA H100"},
    )
    with pytest.raises(ValueError, match="scope|protocol"):
        list(boards.load_runs([tmp_path], False))


def test_nabla_uses_its_own_command_metrics_and_export(tmp_path, monkeypatch):
    assert train.METHODS["nablamimic"] == "NablaMimic"
    adapter = SimpleNamespace(command=lambda *args: args, training_metrics=lambda root: {"ok": True})
    monkeypatch.setitem(sys.modules, "mimicplayground.nabla", adapter)
    args = (tmp_path, sys.executable, tmp_path, tmp_path, 0, False, "budget30", tmp_path)
    assert train.command("nablamimic", *args) == args
    assert train.training_metrics(tmp_path, "nablamimic") == {"ok": True}

    def export(cmd, **kw):
        assert cmd[1] == "tools/nabla_export.py" and len(cmd) == 4
        path = Path(cmd[-1])
        path.parent.mkdir()
        path.touch()
        path.with_suffix(".check.npz").touch()

    monkeypatch.setattr(score.subprocess, "run", export)
    src = tmp_path / "weights/ckpt_100.npz"
    src.parent.mkdir()
    src.touch()
    ckpt = {"file": src.name, "sha256": data.sha(src), "seconds": 1}
    policy = score.policy_for(
        SimpleNamespace(run=tmp_path, python=Path(sys.executable), party=None), {"method": "nablamimic"}, ckpt
    )
    assert policy.is_file()


def test_research_gets_identical_replay_but_cannot_rank(tmp_path, monkeypatch):
    from mimicplayground.catalog import BONES

    info = {
        "scope": BONES.scope,
        "protocol": "research-fixed-updates-v1",
        "status": "completed",
        "budget_s": 1800,
        "states": "verified",
        "fixture_sha256": "abc",
        "revision": "local-v003",
    }
    evaluate.save(tmp_path / "run.json", info)
    evaluate.save(tmp_path / "checkpoints.json", [{"file": "ckpt_0001.npz"}])
    identity = {k: info[k] for k in ("revision", "states", "fixture_sha256")}
    identity.update(scope="subset", protocol=BONES.protocol)
    monkeypatch.setattr(score, "selection", lambda *args: (identity, []))
    monkeypatch.setattr(score, "policy_for", lambda *args: tmp_path / "policy.onnx")

    def run(policy, xml, out, *args, **kwargs):
        out.mkdir()
        return identity | {"profiles": {"nominal": {"failed": 0}}}

    monkeypatch.setattr(score, "evaluate", run)
    args = SimpleNamespace(
        run=tmp_path, store=tmp_path, stage="quick", select=None, workers=1, batch=1, xml=tmp_path
    )
    assert score.score_run(args)["scored"] == 1
    with pytest.raises(ValueError, match="protocol"):
        list(boards.load_runs([tmp_path], False))
