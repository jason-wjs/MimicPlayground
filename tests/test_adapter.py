import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mimicplayground import adapter, cli, score, train
from mimicplayground.data import sha


def call(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["mplay", *map(str, args)])
    cli.main()
    return json.loads(capsys.readouterr().out)


def test_external_cpu_smoke_and_queued_export_are_explicit(tmp_path, monkeypatch, capsys):
    script = tmp_path / "a local adapter.py"
    script.write_text(
        "import sys, os, pathlib, json\n"
        "assert sys.argv[1] == 'train' and os.environ['CUDA_VISIBLE_DEVICES'] == ''\n"
        "assert os.environ['MPLAY_METHOD'] == 'local-v1'\n"
        "assert 0 < float(os.environ['MPLAY_START_MONOTONIC']) <= __import__('time').monotonic()\n"
        "assert sys.argv.pop() == '--smoke'\n"
        "opts = dict(zip(sys.argv[2::2], sys.argv[3::2], strict=True))\n"
        "assert opts['--seed'] == '2' and opts['--recipe'] == 'budget30'\n"
        "assert opts['--budget-s'] == '1800'\n"
        "assert (pathlib.Path(opts['--store'])/'states.npy').exists()\n"
        "out = pathlib.Path(opts['--out'])\n"
        "out.mkdir()\n"
        "(out/'train_log.csv').write_text('iteration,sim_steps,loss,it_per_s\\n1,30,0.4,200\\n')\n"
        "(out/'ckpt_000001.npz').write_bytes(b'example')\n"
    )
    out = tmp_path / "run"
    base = ("--smoke", "--python", sys.executable, "--adapter", script)
    result = call(
        monkeypatch,
        capsys,
        "train",
        "local-v1",
        "--repo",
        ".",
        "--out",
        out,
        "--seed",
        "2",
        "--recipe",
        "budget30",
        *base,
    )
    assert result["checkpoints"] == 1
    info = json.loads((out / "run.json").read_text())
    assert info["external_adapter_sha256"] == sha(script)
    assert info["scope"] == "smoke" and info["status"] == "completed"
    assert not info["gpu"] and json.loads((out / "environment.json").read_text())["driver"] is None
    assert train.training_metrics(out, info["method"])["logged_steps"] == 30
    spool = tmp_path / "queue"
    job = call(monkeypatch, capsys, "queue", "add", spool, out, *base)
    assert job["job"]["adapter"] == str(script)
    ck = json.loads((out / "checkpoints.json").read_text())[0]
    args = SimpleNamespace(python=Path(sys.executable), run=out, adapter=None)
    with pytest.raises(ValueError, match="adapter"):
        score.policy_for(args, info, ck)
    args.adapter = script
    script.write_text("raise AssertionError('untrusted code')\n")
    with pytest.raises(ValueError, match="adapter"):
        score.policy_for(args, info, ck)
    assert not (out / "eval" / ck["file"]).exists()


@pytest.mark.parametrize("name", ["../test", "Demo!", "", "xmimic", "nablamimic", "-script", "a" * 49])
def test_external_adapter_cannot_impersonate_a_builtin_or_create_invalid_keys(tmp_path, name):
    with pytest.raises(ValueError, match="adapter|method"):
        train.command(name, tmp_path, "python", tmp_path, tmp_path, 0, False, adapter=Path(__file__))


def test_an_external_method_requires_an_explicit_adapter_and_a_pinned_repo(tmp_path):
    args = SimpleNamespace(method="mytracker", repo=None, out=tmp_path, adapter=Path(__file__))
    with pytest.raises(ValueError, match="repo"):
        train.train(args)
    args.adapter = None
    with pytest.raises(ValueError, match="adapter"):
        train.train(args)
    with pytest.raises(ValueError, match="adapter|study"):
        train.command(
            "mytracker",
            tmp_path,
            "python",
            tmp_path,
            tmp_path,
            1,
            False,
            "study",
            duration=60,
            adapter=Path(__file__),
        )


@pytest.mark.parametrize(
    "next_row", ["1,25,0.1,2", "2,19,0.1,2", "2,30,nan,2", "2,30,0.4,0", "2,30,0.4,inf", "2,1.5,1,2"]
)
def test_external_training_log_has_finite_monotone_observations(tmp_path, next_row):
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "train_log.csv").write_text(
        "iteration,sim_steps,loss,it_per_s\n1,20,0.3,4\n" + next_row + "\n"
    )
    with pytest.raises(ValueError):
        train.training_metrics(tmp_path, "mytracker")


def test_builtin_evidence_must_use_the_same_upstream_and_training_representation():
    report = {}
    run = {
        "method": "partymimic",
        "commit": "1" * 40,
        "recipe": "official",
        "party_loader_sha256": "2" * 64,
        "training_reference": "stream-fp32",
        "seed": 1,
    }
    adapter.identify(run, report)
    adapter.identify(run | {"seed": 2}, report)
    for change in (
        {"commit": "3" * 40},
        {"party_loader_sha256": None},
        {"party_loader_sha256": "4" * 64},
        {"training_reference": "compact-qd"},
        {"recipe": "study"},
    ):
        with pytest.raises(ValueError):
            adapter.identify(run | change, report)


def test_external_evidence_is_bound_to_the_exporter_and_git_commit(tmp_path):
    info = {
        "method": "example",
        "commit": "c" * 40,
        "external_adapter_sha256": "a" * 64,
        "adapter_contract_sha256": "b" * 64,
        "recipe": "official",
    }
    implementations = {}
    adapter.identify(info, implementations)
    adapter.identify(info | {"seed": 2}, implementations)
    for key, value in (
        ("commit", "a" * 40),
        ("external_adapter_sha256", "b" * 64),
        ("external_adapter_sha256", None),
        ("adapter_contract_sha256", "c" * 64),
        ("method", "=test"),
        ("recipe", "study"),
    ):
        with pytest.raises(ValueError):
            adapter.identify(info | {key: value}, implementations)
    policy = tmp_path / "policy.onnx"
    policy.write_bytes(b"policy")
    fixture = policy.with_suffix(".check.npz")
    fixture.write_bytes(b"fixture")
    ckpt = {"file": "ckpt_000001.pt", "seconds": 2.1, "sha256": "4" * 64}
    record = ckpt | {
        "policy_sha256": sha(policy),
        "check_sha256": sha(fixture),
        "external_adapter_sha256": "a" * 64,
    }
    (tmp_path / "export.json").write_text(json.dumps(record))
    assert score.verified_policy(tmp_path, ckpt, info) == policy
    with pytest.raises(ValueError):
        score.verified_policy(tmp_path, ckpt, info | {"external_adapter_sha256": "c" * 64})


def test_external_parity_inputs_must_match_the_live_control_interface(tmp_path):
    path = tmp_path / "policy.check.npz"
    fixture = {
        name: np.zeros((8, *shape), np.float32)
        for name, shape in (("history", (10, 99)), ("goal", (730,)), ("action", (29,)))
    }
    np.savez(path, **fixture)
    adapter.check_fixture(path)
    for k, v in (
        ("history", np.zeros((8, 10, 96), np.float32)),
        ("goal", np.zeros((8, 730), np.float64)),
        ("action", np.full((8, 29), np.nan, np.float32)),
        ("extra", np.zeros((8, 5), np.float32)),
    ):
        np.savez(path, **(fixture | {k: v}))
        with pytest.raises(ValueError):
            adapter.check_fixture(path)
