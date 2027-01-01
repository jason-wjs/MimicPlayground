import json
import os
import sys
from pathlib import Path

import pytest

from mimicplayground import replay_benchmark as bench
from mimicplayground.sim import build_model


def test_cli_benchmark_is_separate_from_evaluation_and_restores_cpu_mask(tmp_path, monkeypatch, capsys):
    from mimicplayground import cli

    cpus = os.sched_getaffinity(0)
    out = tmp_path / "dev" / "bench.json"
    args = [
        "mplay",
        "replay-bench",
        "missing.onnx",
        "--cpu",
        str(min(cpus)),
        "--synthetic",
        "4",
        "--batches",
        "2",
        "4",
        "--out",
        str(out),
    ]
    monkeypatch.setattr(sys, "argv", args)

    def missing(path):
        assert os.sched_getaffinity(0) == {min(cpus)}
        raise FileNotFoundError(path)

    monkeypatch.setattr(bench, "Policy", missing)
    with pytest.raises(FileNotFoundError, match="missing.onnx"):
        cli.main()
    assert os.sched_getaffinity(0) == cpus and not out.exists()
    monkeypatch.setattr(bench, "benchmark", lambda a: {"diagnostic_only": True, "batches": a.batches})
    cli.main()
    assert (
        json.loads(capsys.readouterr().out)
        == json.loads(out.read_text())
        == {
            "diagnostic_only": True,
            "batches": [2, 4],
        }
    )
    with pytest.raises(FileExistsError):
        cli.main()


def measure(n, fell=False):
    return {"steps": n, "failed": fell, "mpjpe_mm": 120 / n}


def test_parity_requires_aligned_ids_and_reports_cancelling_failures():
    base = {0: measure(10), 1: measure(3, True), 2: measure(10)}
    new = {2: measure(10), 1: measure(10), 0: measure(3, True)}
    diff = bench.difference(base, new)
    assert diff == {
        "different_clips": 2,
        "different_terminations": 2,
        "max_step_difference": 7,
        "max_mpjpe_difference_mm": 28.0,
    }
    with pytest.raises(ValueError):
        bench.difference(base, {3: measure(10)})


@pytest.mark.parametrize("batches,repeats", [([], 1), ([1, 1], 2), ([0], 1), ([10], 1), ([2], 0)])
def test_validate_benchmark_parameters(batches, repeats):
    with pytest.raises(ValueError):
        bench.sweep(None, None, list(range(8)), "nominal", batches, repeats)


def test_loss_of_reproducibility_is_not_a_speed_record(monkeypatch):
    seen = []

    def unstable(model, policy, clips, profile):
        seen.append(len(clips))
        return {k: measure(len(seen)) for k in clips}

    monkeypatch.setattr(bench, "rollouts", unstable)
    with pytest.raises(ValueError, match="repeat"):
        bench.sweep(None, None, [0, 1, 2, 3], "nominal", [4, 2], 2)


def test_benchmark_replays_the_controller_and_keeps_public_summary_small():
    import numpy as np

    xml = Path("external/MimicNow/data/g1_description/g1_29dof.xml")
    if not xml.exists():
        pytest.skip("Requires the checked-out G1 XML")
    model = build_model(xml)

    class ZeroPolicy:
        pose = False
        private_name = "private"

        def run(self, data):
            return np.zeros((len(data["history"]), 29), np.float32)

    clips = bench.synthetic(4)
    result = bench.sweep(model, ZeroPolicy(), clips, "dr", [4, 1], 1)
    assert [r["batch"] for r in result] == [4, 1]
    for row in result:
        assert row["different_clips"] == row["different_terminations"] == 0
        assert row["steps_per_s"] > 0
        assert row["steps"] > 0
    assert result[0]["relative_throughput"] == 1
    assert "private" not in json.dumps(result)
    with pytest.raises(ValueError):
        bench.synthetic(5)


def test_buffer_probe_only_runs_with_paired_reference(monkeypatch, tmp_path):
    from mimicplayground import cli

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mplay",
            "replay-bench",
            "missing.onnx",
            "--synthetic",
            "4",
            "--buffered",
            "--cpu",
            str(min(os.sched_getaffinity(0))),
            "--out",
            str(tmp_path / "out"),
        ],
    )
    with pytest.raises(ValueError, match="step-probe"):
        cli.main()


def test_full_probe_uses_the_whole_ordered_selection_and_stays_diagnostic(monkeypatch, tmp_path):
    from argparse import Namespace

    import numpy as np

    args = Namespace(
        full=True,
        store=tmp_path,
        step_probe=2,
        buffered=False,
        policy=tmp_path / "model.onnx",
        xml=tmp_path / "model.xml",
        cpu=min(os.sched_getaffinity(0)),
        profile="nominal",
        batches=None,
        repeats=1,
    )
    args.policy.touch()
    args.xml.touch()
    np.save(tmp_path / "states.npy", np.zeros((8, 76)))

    def select(store, split, raw):
        assert split == "full"
        return {"protocol": "example", "ids_sha256": "x", "states": "y"}, [(0, 0, 3, None), (1, 3, 8, None)]

    monkeypatch.setattr(bench, "selection", select)
    monkeypatch.setattr(bench, "Policy", lambda path: object())
    monkeypatch.setattr(bench, "build_model", lambda path: None)
    from mimicplayground import step_probe

    monkeypatch.setattr(step_probe, "compile_kernel", lambda: object())

    def rolls(model, policy, clips, profile):
        assert [t[0] for t in clips] == [1, 0]
        return {i: measure(len(x)) for i, x, _ in clips}

    monkeypatch.setattr(bench, "rollouts", rolls)
    output = bench.benchmark(args)
    assert output["selection"] == "full" and output["diagnostic_only"] and output["clips"] == 2
    assert output["inputs"]["states"] == "y"
    args.store = None
    with pytest.raises(ValueError, match="--full"):
        bench.benchmark(args)


def test_buffered_predict_uses_disjoint_slots_when_batches_shrink():
    from types import SimpleNamespace

    import numpy as np

    class Binding:
        def clear_binding_inputs(self):
            pass

        def clear_binding_outputs(self):
            pass

        def bind_cpu_input(self, name, x):
            self.value = x

        def bind_ortvalue_output(self, name, out):
            self.output = out

        def run_with_iobinding(self, binding):
            binding.output.update_inplace(self.value)

    binding = Binding()
    policy = SimpleNamespace(
        outputs=["a"],
        session=SimpleNamespace(io_binding=lambda: binding, run_with_iobinding=binding.run_with_iobinding),
    )
    predict = bench.buffered_predict(policy, 4)
    first = predict({"history": np.ones((4, 29), np.float32)})[0]
    last = predict({"history": np.zeros((2, 29), np.float32)})[0]
    assert last.shape == (2, 29) and np.all(first == 1) and np.all(last == 0)


def test_buffered_python_api_requires_the_paired_kernel():
    with pytest.raises(ValueError, match="kernel"):
        bench.sweep(None, None, [None], "nominal", [1], 1, buffered=True)
