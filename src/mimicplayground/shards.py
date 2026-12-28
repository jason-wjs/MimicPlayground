"""Bound pending CPU work and persist independently verifiable, private batches."""

import fcntl
import hashlib
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


def _write(path, content):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def _json(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


class Journal:
    """The batch boundaries are frozen on the first attempt. Worker count can change."""

    def __init__(self, path, inputs, size, workers):
        self.path = path
        self.started = time.monotonic()
        self.workers = workers
        self.clips = self.reused = self.parts = 0
        self.elapsed = 0
        self.attempt = 1
        manifest = path / "inputs.json"
        self.progress = path / "progress.json"
        if manifest.exists():
            old = json.loads(manifest.read_text())
            if old["inputs"] != inputs:
                raise ValueError(f"Inputs changed, cannot resume {path}. Use a fresh output directory.")
            size = old["size"]
            if self.progress.exists():
                previous = json.loads(self.progress.read_text())
                self.elapsed = previous["active_s"]
                self.attempt += previous["attempt"]
        else:
            if any(path.iterdir()):
                raise ValueError(f"Unrecognized resume directory {path}")
            _write(manifest, _json({"inputs": inputs, "size": size}))
        self.size = size
        self.token = hashlib.sha256(manifest.read_bytes()).digest()

    def file(self, index):
        return self.path / f"{index:08d}.part"

    def digest(self, index, raw):
        return hashlib.sha256(self.token + index.to_bytes(8) + raw).hexdigest().encode()

    def recover(self, index, clips, profiles):
        try:
            tag, _, raw = self.file(index).read_bytes().partition(b"\n")
        except FileNotFoundError:
            return None
        if tag != self.digest(index, raw):
            return None
        group = json.loads(raw)
        if [r["id"] for r in group] != [r[0] for r in clips] or any(
            set(r) != {"id", *profiles} for r in group
        ):
            return None
        self.reused += len(group)
        self.parts += 1
        self.clips += len(group)
        return group

    def seal(self, index, group):
        raw = _json(group)
        _write(self.file(index), self.digest(index, raw) + b"\n" + raw)
        self.parts += 1
        self.clips += len(group)
        self.record()

    def record(self):
        info = {
            "active_s": self.elapsed + time.monotonic() - self.started,
            "attempt": self.attempt,
            "workers": self.workers,
            "parts": self.parts,
            "clips": self.clips,
            "resumed_clips": self.reused,
        }
        _write(self.progress, _json(info))
        return info

    def finish(self):
        # Publication already succeeded. Only remove files owned by this journal.
        for i in range(self.parts):
            self.file(i).unlink(missing_ok=True)
        self.progress.unlink(missing_ok=True)
        (self.path / "inputs.json").unlink()
        self.path.rmdir()


@contextmanager
def publication(out, inputs, size, workers):
    """Never expose an incomplete result directory, even on the first attempt."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp) / "result"
        dest.mkdir()
        if inputs is None:
            yield dest, None
            dest.rename(out)
            return
        path = out.with_name(f".{out.name}.partial")
        path.mkdir(mode=0o700, exist_ok=True)
        fd = os.open(path, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if out.exists():
                raise FileExistsError(out)
            journal = Journal(path, inputs, size, workers)
            try:
                yield dest, journal
            except BaseException:
                journal.record()
                raise
            dest.rename(out)
            journal.finish()
        finally:
            os.close(fd)


def run_batches(jobs, batch_fn, workers, timings, journal=None, guard=None):
    """Submit at most two jobs per worker, even for hundreds of thousands of clips."""
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        pending = {}

        def collect():
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                index = pending.pop(future)
                group = future.result()
                if journal:
                    journal.seal(index, group)
                yield group

        for index, job in enumerate(jobs):
            if journal:
                group = journal.recover(index, job[-2], job[-1])
                if group is not None:
                    yield group
                    continue
            if guard:
                guard()
            if workers == 1:
                group = batch_fn(job, timings)
                if journal:
                    journal.seal(index, group)
                yield group
            else:
                pending[pool.submit(batch_fn, job)] = index
                if len(pending) >= 2 * workers:
                    yield from collect()
        while pending:
            yield from collect()
