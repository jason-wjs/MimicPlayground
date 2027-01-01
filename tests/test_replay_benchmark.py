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
