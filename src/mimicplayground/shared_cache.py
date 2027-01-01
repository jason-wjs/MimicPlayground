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
    path = path.resolve(strict=True)
    fd = os.open(path, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH)
        yield path
    finally:
        os.close(fd)


def build(path, identity, write, verify):
    """Commit a checked directory on the destination filesystem. Never repair in place."""
    path.parent.mkdir(exist_ok=True, parents=True)
    lock = path.with_name(f".{path.name}.prepare.lock")
    fd = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        if path.is_symlink():
            raise ValueError("Cannot build through a cache link")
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


def model_digest(model):
    import hashlib

    import mujoco
    import numpy as np

    buf = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, None, buf)
    return hashlib.sha256(buf).hexdigest()


def builder_digest(*functions):
    import hashlib
    import inspect

    return hashlib.sha256("\n".join(inspect.getsource(f) for f in functions).encode()).hexdigest()


def flash_builder(script):
    """Fingerprint the packing code without importing a trainer or its dependencies."""
    import ast
    import hashlib

    functions = {
        node.name: node
        for node in ast.parse(Path(script).read_bytes()).body
        if isinstance(node, ast.FunctionDef)
    }
    source = "\n".join(ast.dump(functions[name]) for name in ("fill", "_prepare"))
    return hashlib.sha256(source.encode()).hexdigest()
