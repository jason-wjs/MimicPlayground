"""Independent, repeatable cache starts for long duration training comparisons."""

import json
import os
from pathlib import Path

import pytest

from mimicplayground import study_cache
from mimicplayground.data import sha
from mimicplayground.evaluate import save


def warm(tmp_path):
    folder = tmp_path / "source"
    for key in ("cuda", "mn", "triton", "inductor", "warp", "xmimic", "nablaengine", "other"):
        sub = folder / key / "kernels"
        sub.mkdir(parents=True)
        (sub / "binary").write_bytes(key.encode())
        (sub / "empty").mkdir()
    return folder


def archive(folder, record):
    folder.mkdir()
    p = folder / "cache-start.json"
    save(p, record)
    save(
        folder / "training-archive.json",
        {"version": 1, "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)}}},
    )
    return folder


@pytest.mark.parametrize(
    "method,keys",
    [
        ("mimicnow", {"cuda", "mn"}),
        ("partymimic", {"cuda", "inductor", "triton", "warp"}),
        ("xmimic", {"cuda", "xmimic", "nablaengine"}),
    ],
)
def test_separate_writable_snapshots_match_original_bytes(tmp_path, method, keys):
    src = warm(tmp_path)
    master = tmp_path / "master"
    record = study_cache.stage(src, master, method)
    assert set(record) == {"schema", "files", "method", "bytes", "sha256"}
    assert record["files"] == len(keys)
    assert record["bytes"] == sum(map(len, keys))
    assert "kernels" not in json.dumps(record)
    assert {p.name for p in (master / "cache").iterdir()} == keys
    for n in ("a", "b"):
        dest = tmp_path / n
        assert (
            study_cache.stage(master / "cache", dest, method, expected=master / "cache-start.json") == record
        )
        assert (dest / "cache/cuda/kernels/empty").is_dir()
        kernel = dest / "cache/cuda/kernels/binary"
        assert not os.path.samefile(kernel, master / "cache/cuda/kernels/binary")
        kernel.write_bytes(b"warm after training")
        assert (src / "cuda/kernels/binary").read_bytes() == b"cuda"
    with pytest.raises(FileExistsError):
        study_cache.stage(src, master, method)


@pytest.mark.parametrize("fault", ["content", "name", "symlink", "fifo", "mode", "missing", "empty"])
def test_damaged_inputs_do_not_install_a_partial_copy(tmp_path, fault):
    src = warm(tmp_path)
    master = tmp_path / "master"
    study_cache.stage(src, master, "mimicnow")
    cache = master / "cache"
    p = cache / "mn/kernels/binary"
    if fault == "content":
        p.write_bytes(b"xx")
    if fault == "name":
        p.rename(p.with_name("other"))
    if fault == "symlink":
        p.with_name("alias").symlink_to(p)
    if fault == "fifo":
        os.mkfifo(p.with_name("pipe"))
    if fault == "mode":
        p.chmod(0o700)
    if fault == "missing":
        (cache / "cuda").rename(cache / "missing")
    if fault == "empty":
        p.unlink()
    destination = tmp_path / "copy"
    with pytest.raises(ValueError):
        study_cache.stage(cache, destination, "mimicnow", expected=master / "cache-start.json")
    assert not destination.exists()


def test_forbid_recursive_or_unknown_input_and_symlinked_roots(tmp_path):
    src = warm(tmp_path)
    with pytest.raises(ValueError):
        study_cache.stage(src, src / "cuda/inner", "mimicnow")
    with pytest.raises(ValueError):
        study_cache.stage(src, tmp_path / "out", "other")
    alias = tmp_path / "alias"
    alias.symlink_to(src)
    with pytest.raises(ValueError):
        study_cache.stage(alias, tmp_path / "out", "mimicnow")


def test_pair_requires_identical_archived_starting_records(tmp_path):
    record = study_cache.stage(warm(tmp_path), tmp_path / "out", "mimicnow")
    a, b = (archive(tmp_path / name, record) for name in ("a", "b"))
    assert study_cache.check_pair(a, b, "mimicnow") is True
    with pytest.raises(ValueError):
        study_cache.check_pair(a, b, "partymimic")
    for i, changes in enumerate(
        [{"sha256": "e" * 64}, {"files": True}, {"bytes": 0}, {"host": "/tmp/private"}]
    ):
        other = archive(tmp_path / str(i), record | changes)
        with pytest.raises(ValueError):
            study_cache.check_pair(a, other, "mimicnow")
    (b / "cache-start.json").write_text(json.dumps(record))
    with pytest.raises(ValueError):
        study_cache.check_pair(a, b, "mimicnow")
    with pytest.raises(ValueError):
        study_cache.check_pair(a, tmp_path / "missing", "mimicnow")


def test_cli_copy_can_be_checked_before_training(tmp_path, capsys):
    src = warm(tmp_path)
    dest = tmp_path / "clone"
    study_cache.main([str(src), str(dest), "--method", "partymimic"])
    record = json.loads(capsys.readouterr().out)
    assert record == json.loads((dest / "cache-start.json").read_text())
    assert all(str(p) not in json.dumps(record) for p in (Path(src), Path(dest)))


def test_copy_changed_in_flight_is_never_exposed_as_ready(tmp_path, monkeypatch):
    original = study_cache.shutil.copytree

    def copied(src, dest, *args, **kwargs):
        path = original(src, dest, *args, **kwargs)
        if Path(dest).name == "cuda":
            (Path(dest) / "kernels/binary").write_bytes(b"changed")
        return path

    monkeypatch.setattr(study_cache.shutil, "copytree", copied)
    target = tmp_path / "staged"
    with pytest.raises(ValueError, match="changed"):
        study_cache.stage(warm(tmp_path), target, "partymimic")
    assert not target.exists()
