"""Rebuild a ranked release from snapshots without modifying public or private files."""

import json
import shutil
import sys
from pathlib import Path

import pytest

from mimicplayground import boards, cli, latency_study, replay_archive, report
from mimicplayground.compare import read
from mimicplayground.data import sha
from mimicplayground.evaluate import save

ROOT = Path(__file__).resolve().parents[1] / "benchmarks/official_g1_v1"


@pytest.fixture
def reproduction(tmp_path, monkeypatch):
    # Use a real public cohort and stub only the steps that require private measurements.
    directory = tmp_path / "comparison"
    shutil.copytree(ROOT / "comparison", directory)
    path = directory.with_suffix(".json")
    shutil.copyfile(ROOT / "comparison.json", path)
    receipt = read(ROOT / "comparison-replays.json")
    save(tmp_path / "comparison-replays.json", receipt)
    roots = [tmp_path / "private" / key for key in read(directory / "dataset_manifest.json")["runs"]]
    args = ["mplay", "audit-replays", *map(str, roots), "--reproduce", str(path)]
    timings = []
    for root in roots:
        timings.append([root, root / "repeat"])
        args.extend(["--latency-pair", *map(str, timings[-1])])
    args.extend(["--latency-store", str(tmp_path / "data")])
    sources, runs, calls = object(), object(), []
    result = read(path)

    def audit(paths, **kwargs):
        assert paths == roots
        calls.append("inventory")
        return receipt

    def trials(paths, pairs, store):
        assert paths == roots and pairs == timings and store == tmp_path / "data"
        calls.append("trials")
        return sources

    def load(paths, smoke, timing_sources):
        assert paths == roots and not smoke and timing_sources is sources
        calls.append("evidence")
        return runs

    def board(data, gates):
        assert data is runs and gates == result["gates"]
        calls.append("scores")
        return {k: v for k, v in result.items() if k != "scope"}

    def emit(out, paths, data, baseline, *, paired_conditions, timing_sources, include_stress):
        assert not out.exists() and paths == roots and data == result
        assert baseline == "partymimic" and paired_conditions and timing_sources is sources
        assert include_stress == ("stress_overlap" in read(directory / "conditions.json"))
        calls.append("tables")
        shutil.copytree(ROOT / "comparison", out)

    monkeypatch.setattr(replay_archive, "audit", audit)
    monkeypatch.setattr(latency_study, "release_sources", trials)
    monkeypatch.setattr(boards, "load_runs", load)
    monkeypatch.setattr(boards, "boards", board)
    monkeypatch.setattr(report, "release", emit)
    monkeypatch.setattr(sys, "argv", args)
    return path, args, calls, receipt


def test_rebuild_uses_the_published_protocol_and_leaves_no_files(reproduction, capsys):
    path, _, calls, receipt = reproduction

    def files():
        return {p: sha(p) if p.is_file() else "dir" for p in path.parent.rglob("*")}

    before = files()
    cli.main()
    assert files() == before
    assert calls == ["inventory", "trials", "evidence", "scores", "tables"]
    assert json.loads(capsys.readouterr().out) == receipt


def test_rebuild_can_share_the_same_checked_columns_between_both_steps(reproduction, monkeypatch):
    from mimicplayground import replay_columns

    _, args, calls, _ = reproduction
    args.extend(["--final-readers", "2"])
    shared = object()
    original_load, original_release = boards.load_runs, report.release

    def prepare(paths, n):
        assert n == 2
        calls.append("columns")
        return shared

    def load(*a, finals, **kwargs):
        assert finals is shared
        return original_load(*a, **kwargs)

    def release(*a, finals, **kwargs):
        assert finals is shared
        return original_release(*a, **kwargs)

    monkeypatch.setattr(replay_columns, "prepare", prepare)
    monkeypatch.setattr(boards, "load_runs", load)
    monkeypatch.setattr(report, "release", release)
    cli.main()
    assert calls == ["inventory", "trials", "columns", "evidence", "scores", "tables"]


@pytest.mark.parametrize(
    "name",
    [
        "comparison.json",
        "comparison/conditions.json",
        "comparison/dataset_manifest.json",
        "comparison/paired.json",
        "comparison/pareto.json",
    ],
)
def test_rebuild_detects_even_an_extra_byte_in_a_published_file(reproduction, name):
    path, *_ = reproduction
    target = path.parent / name
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(ValueError, match=target.name):
        cli.main()


def test_rebuild_rejects_a_different_private_inventory_before_scoring(reproduction):
    path, _, calls, receipt = reproduction
    save(path.parent / "comparison-replays.json", receipt | {"inventory_sha256": "a" * 64})
    with pytest.raises(ValueError, match="inventory"):
        cli.main()
    assert "evidence" not in calls


def test_rebuild_requires_the_published_latency_pairs(reproduction):
    _, args, calls, _ = reproduction
    del args[args.index("--latency-pair") :]
    with pytest.raises(ValueError, match="latency"):
        cli.main()
    assert "evidence" not in calls


@pytest.mark.parametrize("name", ["fixed_budget.csv", "speedrun.csv", "paired.json", "conditions.json"])
def test_rebuild_requires_every_table_even_if_public_copies_are_valid(reproduction, monkeypatch, name):
    original = report.release

    def incomplete(out, *args, **kwargs):
        original(out, *args, **kwargs)
        (out / name).unlink()

    monkeypatch.setattr(report, "release", incomplete)
    with pytest.raises(ValueError, match=name):
        cli.main()


def test_orphaned_latency_arguments_do_not_trigger_a_snapshot_scan(reproduction):
    _, args, calls, _ = reproduction
    i = args.index("--reproduce")
    del args[i : i + 2]
    with pytest.raises(SystemExit):
        cli.main()
    assert not calls
