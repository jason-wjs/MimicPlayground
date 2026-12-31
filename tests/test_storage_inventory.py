"""Read-only storage checks use real directories, hard links, symbolic links and replay queue jobs."""

import json
import os
import sys

import pytest

from mimicplayground import cli
from mimicplayground.evaluate import save


def command(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["mplay", *map(str, args)])
    cli.main()
    return json.loads(capsys.readouterr().out)


@pytest.fixture
def roots(tmp_path):
    a, b = tmp_path / "scratch", tmp_path / "archive"
    a.mkdir()
    b.mkdir()
    return a, b


def test_status_counts_a_shared_inode_once_without_following_or_opening_payloads(roots, monkeypatch, capsys):
    scratch, archive = roots
    data = archive / "reference.npy"
    with data.open("wb") as f:
        f.truncate(8 << 20)
    os.link(data, scratch / "hard")
    (scratch / "view").symlink_to(data)
    (scratch / "other").symlink_to(archive, target_is_directory=True)
    (archive / "local").symlink_to(data.name)
    os.mkfifo(scratch / "pipe")
    result = command(monkeypatch, capsys, "storage", "status", "--scratch", scratch, "--persistent", archive)
    assert result["totals"] == {
        "files": 2,
        "unique_files": 1,
        "logical_bytes": 16 << 20,
        "allocated_bytes": data.stat().st_blocks * 512,
        "symlinks": 3,
        "special": 1,
    }
    assert not result["issues"]["counts"]
    assert {r["path"] for r in result["roots"]} == {str(scratch), str(archive)}
    assert data.stat().st_nlink == 2
    assert (scratch / "view").is_symlink()


def test_persistent_dependencies_and_broken_links_are_visible_without_mutation(roots, monkeypatch, capsys):
    scratch, archive = roots
    store = scratch / "store"
    store.mkdir()
    data = store / "states.npy"
    data.write_bytes(b"frames")
    (archive / "indirect").symlink_to("view")
    (archive / "view").symlink_to("../scratch/store")
    (archive / "missing").symlink_to("gone")
    (archive / "cycle").symlink_to("cycle")
    elsewhere = archive.parent / "external"
    elsewhere.write_text("private")
    (archive / "external").symlink_to(elsewhere)
    args = ("--persistent", archive, "--scratch", scratch)
    summary = command(monkeypatch, capsys, "storage", "status", *args)
    assert summary["issues"]["counts"] == {"scratch_dependency": 2, "unresolved": 2, "outside": 1}
    why = command(monkeypatch, capsys, "storage", "why", data, *args)
    assert {i["path"] for i in why["references"]["links"]} == {str(archive / n) for n in ("view", "indirect")}
    assert why["references"]["target"] == str(data)
    assert not why["references"]["jobs"]
    assert data.read_bytes() == b"frames"
    assert all(link.is_symlink() for link in archive.iterdir())


@pytest.mark.parametrize("state", ["queued", "waiting", "blocked", "running", "failed", "done"])
def test_queue_dependencies_include_waits_retries_and_directory_aliases(state, roots, monkeypatch, capsys):
    scratch, archive = roots
    run = scratch / "run"
    run.mkdir()
    save(run / "run.json", {"status": "running"})
    store = archive / "bones"
    store.mkdir()
    data = store / "states.npy"
    data.touch()
    alias = scratch / "local-store"
    alias.symlink_to(store)
    queue = scratch / "queue"
    item = command(
        monkeypatch, capsys, "queue", "add", queue, run, "--store", alias, "--python", sys.executable
    )
    path = queue / (item["id"] + ".json")
    save(path, item | {"state": state})
    before = path.read_bytes()
    for focus, field in [(data, "store"), (run / "weights", "run"), (alias, "store")]:
        result = command(monkeypatch, capsys, "storage", "why", focus, "--scratch", scratch, "--queue", queue)
        assert result["queues_checked"] == [{"path": str(queue), "counts": {state: 1}}]
        jobs = result["references"]["jobs"]
        assert len(jobs) == int(state != "done")
        if jobs:
            assert jobs[0]["id"] == item["id"] and jobs[0]["fields"] == [field] and jobs[0]["state"] == state
    assert path.read_bytes() == before


def test_conflicting_roots_and_missing_queue_do_not_produce_a_clean_report(roots, monkeypatch, capsys):
    scratch, archive = roots
    nested = scratch / "nested"
    nested.mkdir()
    for a, b in [(scratch, scratch), (scratch, nested), (nested, scratch)]:
        with pytest.raises(ValueError, match="overlap"):
            command(monkeypatch, capsys, "storage", "status", "--scratch", a, "--persistent", b)
    with pytest.raises((ValueError, FileNotFoundError)):
        command(
            monkeypatch, capsys, "storage", "status", "--scratch", scratch, "--queue", archive / "missing"
        )


def test_intermediate_scratch_alias_is_a_dependency_even_when_the_target_is_durable(
    roots, monkeypatch, capsys
):
    scratch, archive = roots
    target = archive / "checkpoint.pt"
    target.write_bytes(b"retained")
    shortcut = scratch / "checkpoint.pt"
    shortcut.symlink_to(target)
    (archive / "release").symlink_to(shortcut)
    report = command(monkeypatch, capsys, "storage", "status", "--persistent", archive, "--scratch", scratch)
    assert report["issues"]["counts"] == {"scratch_dependency": 1}
    assert report["issues"]["examples"][0]["resolved"] == str(target)


def test_repeat_roots_and_cross_root_hardlinks_share_allocated_blocks(roots, monkeypatch, capsys):
    scratch, archive = roots
    file = archive / "weights"
    file.write_bytes(b"content" * 10000)
    for name in ("a", "b"):
        for root in roots:
            os.link(file, root / name)
    report = command(
        monkeypatch,
        capsys,
        "storage",
        "status",
        "--persistent",
        archive,
        "--scratch",
        scratch,
        "--scratch",
        scratch,
    )
    assert len(report["roots"]) == 2
    for r in [*report["roots"], report["totals"]]:
        assert r["allocated_bytes"] == file.stat().st_blocks * 512
    assert report["totals"]["files"] == 5 and report["totals"]["unique_files"] == 1


def test_unresolved_link_targets_remain_queryable_through_aliases(roots, monkeypatch, capsys):
    scratch, archive = roots
    (scratch / "alias").symlink_to("missing-dir")
    (archive / "release").symlink_to("../scratch/alias/missing-file")
    (archive / "loop").symlink_to("loop")
    args = ("--persistent", archive, "--scratch", scratch)
    report = command(monkeypatch, capsys, "storage", "why", scratch / "missing-dir/missing-file", *args)
    assert report["issues"]["counts"] == {"unresolved": 3}
    assert {r["path"] for r in report["references"]["links"]} == {
        str(archive / "release"),
        str(scratch / "alias"),
    }
    loop = command(monkeypatch, capsys, "storage", "why", archive / "loop", *args)
    assert [r["path"] for r in loop["references"]["links"]] == [str(archive / "loop")]
