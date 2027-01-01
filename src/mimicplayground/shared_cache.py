"""Immutable training caches. Serialize only builders for the same destination."""

import fcntl
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

INDEX = "cache-identity.json"


def check(path, identity):
    if (
        path.is_symlink()
        or (path / INDEX).is_symlink()
        or not (path / INDEX).is_file()
        or json.loads((path / INDEX).read_bytes()) != identity
    ):
        raise ValueError(
            "Training cache identity mismatch. Prepare a fresh destination without overwriting this one."
        )


@contextmanager
def reader(path):
    fd = os.open(path, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH)
        yield
    finally:
        os.close(fd)


def build(path, identity, write, verify):
    """Commit a checked directory on the destination filesystem. Never repair in place."""
    path.parent.mkdir(exist_ok=True, parents=True)
    lock = path.with_name(f".{path.name}.prepare.lock")
    fd = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        if os.path.lexists(path):
            with reader(path):
                check(path, identity)
                verify(path)
            return False
        with TemporaryDirectory(dir=path.parent, prefix=".preparing-") as tmp:
            stage = Path(tmp) / "cache"
            stage.mkdir(mode=0o700)
            write(stage)
            verify(stage)
            (stage / INDEX).write_text(json.dumps(identity, sort_keys=True))
            if os.path.lexists(path):
                raise FileExistsError(path)
            stage.rename(path)
        return True
    finally:
        os.close(fd)
