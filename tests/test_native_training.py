import json
from types import SimpleNamespace

import pytest

from mimicplayground import train
from mimicplayground.catalog import BONES


def arguments(folder):
    return SimpleNamespace(
        out=folder / "run",
        repo=folder,
        python=folder / "python",
        smoke=False,
        store=folder,
        method="nablamimic",
        recipe="official",
        seed=0,
        cache=None,
    )


@pytest.mark.parametrize("bad", [{"method": "xmimic"}, {"smoke": True}, {"recipe": "budget30"}])
def test_long_observer_cannot_be_used_for_timed_comparisons(tmp_path, bad):
    args = arguments(tmp_path)
    vars(args).update(bad)
    with pytest.raises(ValueError, match="native"):
        train.train(args, native_nabla=True)
    assert not args.out.exists()


@pytest.mark.parametrize("native", [True, False])
def test_long_run_requires_separate_validation_before_replay(tmp_path, monkeypatch, native):
    args = arguments(tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(
        train.subprocess,
        "check_output",
        lambda *a, **kw: "H100, 81920, GPU_ID" if a[0][0] == "nvidia-smi" else "commit",
    )
    monkeypatch.setattr(
        train,
        "library",
        lambda *a: ({"dataset": BONES.dataset, "revision": "rev", "states_sha256": "a"}, None),
    )
    (tmp_path / "evaluation.npz").touch()
    (tmp_path / "nabla").mkdir()
    monkeypatch.setattr(train, "command", lambda *a, **kw: ["run"])
    monkeypatch.setattr(train, "environment", lambda *a: {})
    monkeypatch.setattr(train, "sha", lambda path: "x")
    observed = []

    def observe(cmd, root, out, env, budget):
        info = json.loads((out / "run.json").read_text())
        observed.append((budget, info["status"]))
        return [{"seconds": 1200}]

    monkeypatch.setattr(train, "monitor", observe)
    train.train(args, native_nabla=native)
    info = json.loads((args.out / "run.json").read_text())
    if native:
        assert info["recipe"] == "native6h" and info["timing_eligible"] is False
        assert info["budget_s"] == 21600 and info["observer_limit_s"] == 22800
        assert observed == [(22800, "running")] and info["status"] == "validating"
    else:
        assert info["recipe"] == "official" and info["budget_s"] == 1800
        assert observed == [(1800, "running")] and info["status"] == "completed"
