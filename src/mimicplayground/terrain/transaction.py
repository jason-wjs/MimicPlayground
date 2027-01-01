"""Keep even a killed worker's dense staging file inside one locked, private journal."""

import fcntl
import os
from contextlib import contextmanager

from ..compare import read
from ..shards import Journal


def _inspect(path, allowed):
    for f in path.iterdir():
        if f.name not in allowed or f.is_symlink() or not f.is_file() or f.stat().st_nlink != 1:
            raise ValueError(f"Unrecognized terrain staging entry {f}")


@contextmanager
def _locked(path, parts):
    fd = os.open(path, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        names = {"inputs.json", "inputs.tmp", "progress.json", "progress.tmp"}
        names.update(f"{i:08d}.{ext}" for i in range(parts) for ext in ("part", "tmp"))
        stage = path / "result"
        for f in path.iterdir():
            if f == stage and f.is_dir() and not f.is_symlink():
                _inspect(f, {"trace.npy", "trials.jsonl", "summary.json", "summary.tmp"})
            elif f.name not in names or f.is_symlink() or not f.is_file() or f.stat().st_nlink != 1:
                raise ValueError(f"Unrecognized terrain journal entry {f}")
        yield stage
    finally:
        os.close(fd)


@contextmanager
def publish(out, inputs, size, workers, parts):
    """Atomically publish after all shards, with only one staging area per replay."""
    out.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(out):
        raise FileExistsError(out)
    path = out.with_name(f".{out.name}.partial")
    path.mkdir(mode=0o700, exist_ok=True)
    with _locked(path, parts) as stage:
        if os.path.lexists(out):
            raise FileExistsError(out)
        if set(path.iterdir()) == {path / "inputs.tmp"}:
            (path / "inputs.tmp").unlink()
        journal = Journal(path, inputs, size, workers)
        if journal.size != size:
            raise ValueError("Terrain shard boundaries changed")
        for tmp in path.glob("*.tmp"):
            tmp.unlink()
        stage.mkdir(mode=0o700, exist_ok=True)
        try:
            yield stage, journal
            if journal.parts != parts:
                raise ValueError("Incomplete terrain journal")
        except BaseException:
            journal.record()
            raise
        stage.rename(out)
        journal.finish()


def finish_published(out, inputs, parts):
    """Finish an interrupted cleanup only after the published result passes a full audit."""
    path = out.with_name(f".{out.name}.partial")
    if not path.exists():
        return
    with _locked(path, parts) as stage:
        if stage.exists():
            raise ValueError("Unexpected staging data beside a complete terrain replay")
        manifest = path / "inputs.json"
        if manifest.exists():
            if read(manifest)["inputs"] != inputs:
                raise ValueError("Stale journal belongs to another replay")
            for i in range(parts):
                (path / f"{i:08d}.part").unlink(missing_ok=True)
            (path / "progress.json").unlink(missing_ok=True)
            manifest.unlink()
        path.rmdir()
