"""Run independent CPU replays concurrently within one drain's worker budget."""

import atexit
import multiprocessing as mp
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from copy import copy
from functools import lru_cache
from multiprocessing.reduction import DupFd
from pathlib import Path

from . import replay_queue as queue
from .replay_capacity import admission_sample


class _KeepLock:
    """Keep the dispatcher's flock even if it dies before its scoring children."""

    def __init__(self, lock):
        self.lock = lock

    def __reduce__(self):
        # Transfer the same open file description once to each spawned child.
        return _KeepLock, (DupFd(self.lock),)

    def __call__(self):
        atexit.register(os.close, self.lock.detach())


def _executor(n, lock):
    return ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("spawn"), initializer=_KeepLock(lock))


_cached = lru_cache(maxsize=1)(queue.verified_selections)


def _run(item, options):
    select = _cached() if options.cache_selections else queue.selection
    return queue._attempt(item, options, select)


def _paths(job):
    root = Path(job["run"]).resolve()
    input_path = job.get("reuse_from") or job.get("failures_from")
    source = Path(input_path).resolve() if input_path else None
    return root, source


def _conflict(left, right):
    a, src = left
    b, other = right
    return (
        a == b
        or (other is not None and other.is_relative_to(a))
        or (src is not None and src.is_relative_to(b))
    )


def _ready(options, attempted, active, slots):
    """Select distinct runs in queue order. A latency job is an exclusive barrier."""
    occupied = [paths for paths, _ in active]
    for item in queue._eligible(options, attempted):
        job = item["job"]
        paths = _paths(job)
        if job["stage"] == "latency":
            if not occupied:
                yield item, paths
            return
        if any(_conflict(paths, other) for other in occupied):
            continue
        yield item, paths
        occupied.append(paths)
        slots -= 1
        if not slots:
            return


def _budget(options):
    try:
        total = queue.capacity(
            queue.admission_limits(options),
            workers=options.workers,
            reserve_cpus=options.reserve_cpus,
            reserve_mib=options.reserve_mib,
            worker_mib=options.worker_mib,
        )
    except queue.MemoryPressure:
        # Serial admission applies the configured wait and records a blockage.
        return 1
    if options.pool is not None:
        total = min(total, options.pool_cpus, options.pool_mib // options.worker_mib)
    return total


def drain_independent(options, lock):
    try:
        queue._training_guard(options)
    except queue.replay_pool.Busy:
        return queue._serial(options)
    budget = _budget(options)
    minimum = getattr(options, "min_workers", 1)
    width = min(options.parallel_jobs, budget // minimum, options.limit or budget)
    if width <= 1:
        return queue._serial(options)
    pending = {}
    attempted = set()
    blocked = False
    with _executor(width, lock) as pool:
        while True:
            free = budget - sum(n for _, n in pending.values())
            slots = min(width - len(pending), free // minimum)
            if options.limit:
                slots = min(slots, options.limit - len(attempted))
            if slots and not blocked:
                try:
                    queue._training_guard(options)
                except queue.replay_pool.Busy:
                    return
                ready = list(_ready(options, attempted, pending.values(), slots))
                # One sample bounds the entire wave. Children cannot each spend the same spare CPUs.
                sample = admission_sample(options) if ready else None
                if sample is not None:
                    # Forward one job on a shortage so serial admission records the blockage.
                    free = min(free, max(minimum, sample["worker_cap"]))
                    ready = ready[: free // minimum]
                for i, (item, paths) in enumerate(ready):
                    child = copy(options)
                    child.cpu_sample = sample
                    count, extra = divmod(free, len(ready))
                    child.workers = count + (i < extra)
                    attempted.add(item["id"])
                    pending[pool.submit(_run, item, child)] = paths, child.workers
            if not pending:
                return
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                del pending[future]
                blocked |= future.result()
