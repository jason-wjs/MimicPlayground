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
