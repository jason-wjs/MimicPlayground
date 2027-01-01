import json
import os
import stat

import pytest

from mimicplayground import archive
from mimicplayground.data import sha


@pytest.fixture
def run(tmp_path):
    src = tmp_path / "local"
    weights = src / "weights"
    weights.mkdir(parents=True)
    save = weights / "ckpt_000150.pt"
    save.write_bytes(os.urandom(1024))
    (weights / "train_log.csv").write_text("iteration,wall_h\n150,0.001\n")
    (src / "run.json").write_text(json.dumps({"budget_s": 1800, "status": "completed"}))
    (src / "train.log").write_text("end")
    (src / "environment.json").write_text("{}")
    (src / "gpu.csv").write_text("95,71307,411.32")
    (src / "pilot.txt").touch()
    (src / "eval").mkdir()
    (src / "eval/old").write_text("unrelated")
    (src / "checkpoints.json").write_text(
        json.dumps([{"file": save.name, "seconds": 11.0, "sha256": sha(save)}])
    )
    return src, tmp_path / "durable"


def test_copy_verify_and_preserve_later_scores(run):
    src, dst = run
    report = archive.publish(src, dst)
    assert not stat.S_IMODE(dst.stat().st_mode) & 0o077
    assert report == archive.verify(dst)
    assert report["files"] == 8 and report["bytes"] > 1024
    assert not (dst / "eval").exists() and (dst / "pilot.txt").is_file()
    (dst / "eval").mkdir()
    (dst / "eval/results").write_text("ok")
    assert archive.publish(src, dst) == report
    assert (dst / "eval/results").read_text() == "ok"
    (src / "train.log").write_text("modified")
    with pytest.raises(ValueError, match="differs"):
        archive.publish(src, dst)
    assert (dst / "train.log").read_text() == "end"


@pytest.mark.parametrize("file", ["pilot.txt", "weights/ckpt_000150.pt", "gpu.csv"])
def test_cannot_reuse_corrupted_copy(run, file):
    src, dst = run
    archive.publish(src, dst)
    (dst / file).write_bytes(b"unexpected")
    with pytest.raises(ValueError):
        archive.publish(src, dst)
    with pytest.raises(ValueError):
        archive.verify(dst)


@pytest.mark.parametrize("case", ["checkpoint", "live", "escape", "symlink", "time", "empty", "nonfinite"])
def test_invalid_input_never_becomes_visible(run, case):
    src, dst = run
    manifest = src / "checkpoints.json"
    saves = json.loads(manifest.read_text())
    if case == "checkpoint":
        (src / "weights" / saves[0]["file"]).write_text("modified")
    elif case == "live":
        (src / "run.json").write_text('{"status":"running","budget_s":1800}')
    elif case == "escape":
        saves[0]["file"] = "../train.log"
    elif case == "symlink":
        (src / "weights/link").symlink_to(src / "train.log")
    elif case == "time":
        saves[0]["seconds"] = 1801
    elif case == "empty":
        saves = []
    else:
        saves[0]["seconds"] = float("nan")
    manifest.write_text(json.dumps(saves))
    with pytest.raises(ValueError):
        archive.publish(src, dst)
    assert not dst.exists()


def test_copy_race_rejected(run, monkeypatch):
    src, dst = run
    copy = archive.shutil.copyfile

    def corrupt(path, target):
        copy(path, target)
        if path.name == "pilot.txt":
            target.write_text("changed during copy")

    monkeypatch.setattr(archive.shutil, "copyfile", corrupt)
    with pytest.raises(ValueError):
        archive.publish(src, dst)
    assert not dst.exists()


def test_audit_training_counts_durable_checkpoints_and_excludes_live_evaluation(run, tmp_path):
    src, dst = run
    archive.publish(src, dst)
    (src / "run.json").write_text('{"budget_s":1800,"status":"completed","seed":2}')
    report = archive.audit([src, dst])
    assert report["runs"] == 2 and report["indexed_runs"] == 1
    assert report["files"] == 16 and report["bytes"] > 2048
    assert report["checkpoints"] == 2 and report["checkpoint_bytes"] == 2048
    assert len(report["inventory_sha256"]) == 64
    assert str(tmp_path) not in json.dumps(report) and "ckpt" not in json.dumps(report)
    assert not (src / archive.INDEX).exists()
    (src / "eval/new-part").write_bytes(b"scoring")
    assert archive.audit([dst, src], expected=report) == report
    (src / "train.log").write_text("new")
    with pytest.raises(ValueError, match="inventory"):
        archive.audit([src, dst], expected=report)


def test_training_collection_rejects_copies_and_changed_indexed_logs(run):
    src, dst = run
    archive.publish(src, dst)
    with pytest.raises(ValueError):
        archive.audit([])
    with pytest.raises(ValueError, match="Duplicate"):
        archive.audit([src, dst])
    (dst / "train.log").write_text("new")
    with pytest.raises(ValueError, match="checksums"):
        archive.audit([dst])


def test_training_collection_checks_every_timed_save_even_without_an_archive_index(run):
    src, _ = run
    (src / "weights/ckpt_000150.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checkpoint"):
        archive.audit([src])


def test_compare_collection_requires_a_real_inventory_when_requested(run, tmp_path, monkeypatch, capsys):
    from mimicplayground import cli

    src, _ = run
    previous = tmp_path / "expected.json"
    monkeypatch.setattr("sys.argv", ["mplay", "audit-training", str(src), "--expect", str(previous)])
    previous.write_text("null")
    with pytest.raises(ValueError, match="inventory"):
        cli.main()
    expected = archive.audit([src])
    previous.write_text(json.dumps(expected))
    cli.main()
    assert json.loads(capsys.readouterr().out) == expected


def test_storage_plan_limits_review_to_archived_timed_weights(run, tmp_path):
    from argparse import Namespace

    from mimicplayground import storage

    src, dst = run
    pool = tmp_path / "pool"
    pool.mkdir()
    args = Namespace(
        operation="plan",
        target=src,
        archive=dst,
        replay=None,
        pool=pool,
        managed=False,
        scratch=[src],
        persistent=[dst],
        queue=[],
    )
    archive.publish(src, dst)
    assert storage.inspect(args)["decision"] == "unknown"
    args.managed = True
    result = storage.inspect(args)
    assert result["decision"] == "review" and result["read_only"]
    assert result["review"] == ["weights/ckpt_000150.pt"]
    assert not list(pool.iterdir())
    from mimicplayground.disk_pool import claim

    with claim(pool, [(dst, 1)], 0, [src]):
        assert storage.inspect(args)["decision"] == "busy"
    (dst / "eval").symlink_to(src / "eval")
    assert storage.inspect(args)["decision"] == "busy"
    (dst / "eval").unlink()
    (dst / "train.log").write_text("damaged")
    assert storage.inspect(args)["decision"] == "unknown"
    assert (src / "weights/ckpt_000150.pt").exists()


def test_plan_rechecks_after_slow_verification(run, tmp_path, monkeypatch):
    from argparse import Namespace
    from contextlib import ExitStack

    from mimicplayground import disk_pool, storage

    src, dst = run
    pool = tmp_path / "pool"
    pool.mkdir()
    args = Namespace(
        operation="plan",
        target=src,
        archive=dst,
        replay=None,
        pool=pool,
        managed=True,
        scratch=[src],
        persistent=[dst],
        queue=[],
    )
    archive.publish(src, dst)
    verify = archive.verify
    with ExitStack() as stack:

        def late_reader(*a, **kw):
            stack.enter_context(disk_pool.claim(pool, [(dst, 1)], 0, [src]))
            return verify(*a, **kw)

        monkeypatch.setattr(archive, "verify", late_reader)
        assert storage.inspect(args)["decision"] == "busy"
    monkeypatch.setattr(archive, "verify", verify)
    queue = src / "benchmark-queue"
    queue.mkdir()
    monkeypatch.setattr(
        storage.replay_queue,
        "status",
        lambda q: {
            "counts": {"failed": 1},
            "jobs": [{"state": "failed", "job": {"run": str(src)}, "id": "1"}],
        },
    )
    assert storage.inspect(args)["decision"] == "busy"


def test_plan_does_not_miss_links_created_during_hashing(run, tmp_path, monkeypatch):
    from argparse import Namespace

    from mimicplayground import storage

    src, dst = run
    pool, other = tmp_path / "pool", tmp_path / "other"
    pool.mkdir()
    other.mkdir()
    args = Namespace(
        operation="plan",
        target=src,
        archive=dst,
        replay=None,
        pool=pool,
        managed=True,
        scratch=[src],
        persistent=[dst, other],
        queue=[],
    )
    archive.publish(src, dst)
    verify = archive.verify

    def late_link(*a, **kwargs):
        (other / "input").symlink_to(src / "weights/ckpt_000150.pt")
        return verify(*a, **kwargs)

    monkeypatch.setattr(archive, "verify", late_link)
    assert storage.inspect(args)["decision"] == "busy"
