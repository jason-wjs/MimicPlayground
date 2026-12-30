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


@pytest.mark.parametrize("recipe", ["official", "budget30"])
def test_published_timings_use_one_complete_paired_cohort_and_match_the_table(recipe):
    from mimicplayground.data import sha

    root = Path(__file__).resolve().parents[1] / "benchmarks"
    cohort = root / f"{recipe}_g1_v1" / "comparison"
    manifest = cohort / "dataset_manifest.json"
    data = json.loads(manifest.read_bytes())
    name = "Official" if recipe == "official" else "Budget30"
    report = root / "cpu_replay_v1"
    for readers in (0, 1, 3):
        path = f"report/{recipe}-readers-{readers}.json"
        record = json.loads((report / path).read_bytes())
        wall, cpu, rss = (record.pop(k) for k in ("wall_s", "cpu_s", "sampled_rss_mib"))
        assert 0 < cpu <= 4 * wall and 0 < rss < float("inf")
        assert record == {
            "schema": "g1-report-timing-v1",
            "scope": "bones129k",
            "recipe": recipe,
            "clips": 129514,
            "runs": 12,
            "final_readers": readers,
            "affinity_cpus": 4,
            "matched_files": 7,
            "manifest_sha256": sha(manifest),
        }
        assert data["scope"] == record["scope"] and data["recipe"] == recipe
        assert data["clips"] == record["clips"] and len(data["runs"]) == record["runs"]
        row = f"| [{name}]({path}) | {readers} | {wall:.1f} | {cpu:.1f} | {rss:,.0f} |"
        assert row in (report / "README.md").read_text().splitlines()
