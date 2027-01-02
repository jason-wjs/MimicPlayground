"""Single-host, fail-closed admission and provenance for the terrain development panel."""

import os
import re
import stat
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from .. import disk_pool, replay_pool, replay_queue
from ..compare import read
from ..evaluate import save
from . import freeze, replay, transaction
from .scenes import digest

# Leave room for the MuJoCo compiler cache and a second model during scene changes.
WORKER_MIB = 2304
RESERVE_MIB = 4096
MINIMUM_MIB = RESERVE_MIB + WORKER_MIB
# One dense trace, one base64 journal, metadata and headroom. Recheck between dispatches.
GROWTH_MIB = 1536


def release_cache(folder):
    """Ask the kernel to reclaim clean pages after a verified replay. Never evict globally."""
    advise = getattr(os, "posix_fadvise", None)
    hint = getattr(os, "POSIX_FADV_DONTNEED", None)
    if advise is None or hint is None or folder.is_symlink():
        return False
    try:
        fd = os.open(folder / "trace.npy", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_nlink != 1:
                return False
            advise(fd, 0, 0, hint)
            return True
        finally:
            os.close(fd)
    except OSError:
        # Hints are optional on network filesystems and do not affect replay validity.
        return False


def label(row):
    return f"{row['method']}-s{row['seed']}"


def fresh_save(cutoff, seconds):
    """A slice needs a new checkpoint observed during its own ten-minute window."""
    return cutoff in (600, 1200, 1800) and cutoff - 600 < seconds <= cutoff


def validate(rows):
    versions = {}
    if (
        not rows
        or any(v["seed"] == 0 for v in rows)
        and any(v["seed"] != 0 for v in rows)
        or len({v["cutoff_s"] for v in rows}) != 1
        or len({label(v) for v in rows}) != len(rows)
        or len({v["policy_sha256"] for v in rows}) != len(rows)
    ):
        raise ValueError("Empty or duplicate terrain cohort")
    for v in rows:
        method = v["method"]
        version = (v["training"], v["interface"])
        if (
            not re.fullmatch(r"[a-z][a-z0-9_-]{0,47}", method)
            or type(v["seed"]) is not int
            or v["seed"] not in (0, 1, 2, 3)
            or v["budget_s"] != 1800
            or v["recipe"] != "budget30"
            or versions.setdefault(method, version) != version
        ):
            raise ValueError("Inconsistent training identities or budgets")
        final = v["policy_sha256"] == v["final_policy_sha256"]
        if not fresh_save(v["cutoff_s"], v["seconds"]) or final != (v["cutoff_s"] == 1800):
            raise ValueError(f"Expected a distinct save in the last ten minutes for {label(v)}")


def read_cohort(root, tag):
    cohort = read(root / "cohort.json")
    rows = cohort["policies"]
    validate(rows)
    if cohort["manifest_sha256"] != tag or cohort["cohort_sha256"] != digest([tag, rows]):
        raise ValueError("Terrain cohort changed")
    return cohort


def enroll(root, tag, rows):
    validate(rows)
    cohort = {"manifest_sha256": tag, "policies": rows, "cohort_sha256": digest([tag, rows])}
    with TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp) / "cohort.json"
        save(path, cohort)
        try:
            os.link(path, root / "cohort.json")
        except FileExistsError:
            if read_cohort(root, tag) != cohort:
                raise ValueError("Use a fresh output for a different terrain cohort")
    return cohort


@contextmanager
def resources(opts, root, identity):
    if opts.workers < 1 or opts.floor_mib < 0:
        raise ValueError("Use positive workers and a nonnegative disk floor")
    count = replay_queue.capacity(
        replay_queue.await_memory(MINIMUM_MIB, 15, options=opts),
        workers=opts.workers,
        reserve_cpus=2,
        reserve_mib=RESERVE_MIB,
        worker_mib=WORKER_MIB,
    )

    def guard():
        replay_queue._training_guard(opts)
        if disk_pool.free_bytes(opts.out) < opts.floor_mib << 20:
            raise OSError("Terrain replay reached the free disk floor")
        replay_queue.await_memory(RESERVE_MIB, 15, options=opts)

    with (
        disk_pool.claim(opts.pool, [(opts.out, GROWTH_MIB)], opts.floor_mib, [root, opts.bundle]),
        replay_pool.unique_replay(opts.pool, identity, ["terrain-nominal"]),
        replay_pool.claim(
            opts.pool, opts.pool_cpus, opts.pool_mib, workers=count, worker_mib=WORKER_MIB
        ) as granted,
    ):
        guard()
        yield granted["workers"], guard


def complete(opts, root, spec, path, row):
    """Recheck the destination and worker budget after releasing a pressured replay."""
    retry = getattr(opts, "memory_retry_seconds", 0)
    if retry < 0:
        raise ValueError("Expected a nonnegative memory retry timeout")
    dest = opts.out / label(row)

    def attempt():
        if dest.exists():
            result, _ = replay.audit(opts.bundle, spec, dest)
            if result["inputs"]["policy"] != row:
                raise ValueError("Published terrain run belongs to another policy")
            transaction.finish_published(dest, result["inputs"], replay.parts(spec))
            return result
        identity = [spec["manifest_sha256"], row["policy_sha256"]]
        with resources(opts, root, identity) as (workers, guard):
            try:
                return replay.run(opts.bundle, spec, opts.xml, path, row, dest, workers, guard)
            finally:
                # With one worker the parent owns the policy, motion mappings and MuJoCo model.
                if workers == 1:
                    replay._worker.cache_clear()
                    replay._course.cache_clear()

    try:
        return attempt()
    except replay_queue.MemoryPressure:
        if not retry:
            raise
    # Exit the exception handler before waiting so its traceback cannot retain a trace mapping.
    replay_queue._training_guard(opts)
    replay_queue.await_memory(MINIMUM_MIB, retry, options=opts)
    return attempt()


def sweep(opts):
    """Check every policy before starting the first. Never truncate or repair a completed run."""
    cap = getattr(opts, "max_anon_shmem_slab_mib", None)
    if cap is not None and cap < MINIMUM_MIB:
        raise ValueError(
            f"--max-anon-shmem-slab-mib must allow at least {MINIMUM_MIB} MiB for one worker and reserve"
        )
    spec = freeze.load(opts.bundle, opts.xml)
    candidates = [(root, *replay.candidate(root, spec, opts.cutoff_s)) for root in opts.runs]
    candidates.sort(key=lambda v: (v[2]["seed"], v[2]["method"]))
    opts.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    opts.pool.mkdir(mode=0o700, parents=True, exist_ok=True)
    cohort = enroll(opts.out, spec["manifest_sha256"], [v[2] for v in candidates])
    if opts.seeds and not set(opts.seeds) <= {v[2]["seed"] for v in candidates}:
        raise ValueError("Seed not enrolled")
    completed = []
    for root, path, row in candidates:
        if opts.seeds and row["seed"] not in opts.seeds:
            continue
        result = complete(opts, root, spec, path, row)
        if opts.release_trace_cache:
            release_cache(opts.out / label(row))
        completed.append(
            {
                "policy": label(row),
                "count": result["count"],
                "resumed": result["resumed"],
                "trace_sha256": result["trace_sha256"],
                "steps": result["steps"],
            }
        )
    return {"diagnostic_only": True, "cohort_sha256": cohort["cohort_sha256"], "replays": completed}
