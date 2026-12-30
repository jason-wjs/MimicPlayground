"""Report timings are only comparable after all published measurements match."""

import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest

from mimicplayground.release_check import DOWNLOADS
from tools import time_report


def test_timer_collects_child_resources_and_keeps_only_report_output(tmp_path):
    path = tmp_path / "result"
    metrics = time_report.measured([sys.executable, "-c", "print('result')"], path)
    assert path.read_text() == "result\n"
    assert metrics.keys() == {"wall_s", "cpu_s", "sampled_rss_mib"}
    assert metrics["wall_s"] > 0 and metrics["cpu_s"] >= 0


@pytest.mark.parametrize("altered", [None, "comparison.json", *DOWNLOADS, "conditions.json"])
def test_timing_requires_byte_match_on_each_public_file(tmp_path, monkeypatch, altered):
    expected = tmp_path / "comparison.json"
    expected.write_text("{}")
    directory = expected.with_suffix("")
    directory.mkdir()
    for name in (*DOWNLOADS, "conditions.json"):
        (directory / name).write_text("{}")
    manifest = {
        "baseline": "xmimic",
        "recipe": "official",
        "scope": "full323k",
        "clips": 323439,
        "runs": {"a": {}, "b": {}},
    }
    (directory / "dataset_manifest.json").write_text(json.dumps(manifest))

    def fake(command, target):
        assert command[:4] == [sys.executable, "-m", "mimicplayground.cli", "report"]
        assert command[command.index("--final-readers") + 1] == "3"
        assert command[command.index("--baseline") + 1] == "xmimic"
        assert "--paired-conditions" in command
        assert command.count("--latency-pair") == 2
        folder = Path(command[command.index("--out") + 1])
        folder.mkdir()
        for file in (expected, *directory.iterdir()):
            dest = target if file == expected else folder / file.name
            dest.write_bytes(file.read_bytes() + (b" " if altered == file.name else b""))
        return {"wall_s": 4.0, "cpu_s": 3.0, "sampled_rss_mib": 20.0}

    monkeypatch.setattr(time_report, "measured", fake)
    args = Namespace(
        runs=["secret-a", "secret-b"],
        expect=expected,
        final_readers=3,
        latency_store="secret-store",
        latency_pair=[["secret-a", "repeat-a"], ["secret-b", "repeat-b"]],
    )
    if altered:
        with pytest.raises(ValueError, match=altered):
            time_report.benchmark(args)
    else:
        result = time_report.benchmark(args)
        assert result["runs"] == 2 and result["matched_files"] == 7
        assert result["wall_s"] == 4.0 and result["final_readers"] == 3
        assert "secret" not in json.dumps(result)
