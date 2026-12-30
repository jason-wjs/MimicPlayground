"""Limit concurrent CPU workers across cooperating queues on one host."""

import fcntl
import hashlib
import json
import os
from contextlib import ExitStack, contextmanager
from tempfile import mkstemp


class Busy(RuntimeError):
    """Another dispatcher currently owns the requested capacity."""


class Duplicate(Busy):
    """An identical replay is active. Other jobs may still fit."""


@contextmanager
def _ledger(directory):
    # The pool may share a parent with the queue. Never lock the queue directory twice.
    path = directory / ".mplay-cpu-v1"
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = os.open(path, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield path
    finally:
        os.close(lock)


def _live(path, cpus, mib):
    """Only locked files count. A dead process leaves an immediately reusable slot."""
    previous_workers = previous_mib = 0
    vacant = None
    for entry in path.glob("*.slot"):
        fd = os.open(entry, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd) as f:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                allocation = json.load(f)
                if allocation["cpus"] != cpus or allocation["mib"] != mib:
                    raise ValueError("All active dispatchers must agree on the shared pool budget")
                n, memory = allocation["workers"], allocation["reserved_mib"]
                if (
                    type(n) is not int
                    or not 1 <= n <= cpus
                    or type(memory) is not int
                    or not 1 <= memory <= mib
                ):
                    raise ValueError("Invalid active pool reservation")
                previous_workers += n
                previous_mib += memory
            else:
                vacant = entry
    return previous_workers, previous_mib, vacant


def usage(directory, cpus, mib):
    """Inspect existing reservations under the same lock, without creating a pool."""
    path = directory / ".mplay-cpu-v1"
    try:
        lock = os.open(path, os.O_DIRECTORY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return {"initialized": False, "workers": 0, "reserved_mib": 0}
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        workers, reserved, _ = _live(path, cpus, mib)
        return {"initialized": True, "workers": workers, "reserved_mib": reserved}
    finally:
        os.close(lock)


@contextmanager
def unique_replay(directory, inputs, profiles):
    """Exclude duplicate physics work across copies of the same training run."""
    # The directory mutex protects creation and removal. The profile locks
    # outlive the mutex and are automatically released if the dispatcher dies.
    with ExitStack() as locks:
        owned = []
        try:
            with _ledger(directory) as path:
                for profile in profiles:
                    key = json.dumps([inputs, profile], sort_keys=True, allow_nan=False).encode()
                    entry = path / (hashlib.sha256(key).hexdigest() + ".active")
                    fd = os.open(entry, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
                    locks.callback(os.close, fd)
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError as e:
                        raise Duplicate(
                            f"Another pool worker is replaying this checkpoint under {profile}"
                        ) from e
                    owned.append(entry)
            yield
        finally:
            if owned:
                with _ledger(directory):
                    for entry in owned:
                        entry.unlink(missing_ok=True)


@contextmanager
def claim(directory, cpus, mib, *, workers, worker_mib, min_workers=1):
    """Take one file lock per active job. Admit fewer workers if needed."""
    if any(type(v) is not int or v < 1 for v in (cpus, mib, workers, worker_mib)) or worker_mib > mib:
        raise ValueError("Use positive integer pool budgets with room for at least one worker")
    if type(min_workers) is not int or not 1 <= min_workers <= workers:
        raise ValueError("Invalid minimum worker count")

    fd = None
    try:
        with _ledger(directory) as path:
            used, reserved, slot = _live(path, cpus, mib)
            count = min(workers, cpus - used, (mib - reserved) // worker_mib)
            if count < min_workers:
                raise Busy(f"Shared pool allows {count} workers, need at least {min_workers}")
            allocation = {
                "cpus": cpus,
                "mib": mib,
                "previous_workers": used,
                "previous_mib": reserved,
                "workers": count,
                "reserved_mib": count * worker_mib,
            }
            if slot is None:
                fd, _ = mkstemp(dir=path, suffix=".slot")
            else:
                fd = os.open(slot, os.O_RDWR | os.O_NOFOLLOW)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.ftruncate(fd, 0)
            with os.fdopen(fd, "w", closefd=False) as f:
                json.dump(allocation, f)
        yield allocation
    finally:
        if fd is not None:
            os.close(fd)
