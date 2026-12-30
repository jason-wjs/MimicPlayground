"""Read cgroup usage for capacity estimates and optional CPU admission checks."""

import math
import os
from time import monotonic, sleep

from . import replay_pool, replay_queue


def _usage(groups):
    result = []
    for group in groups:
        path = group / "cpu.max"
        limit, period = path.read_text().split() if path.exists() else ("max", "1")
        if limit != "max" and min(int(limit), int(period)) < 1:
            raise ValueError("Invalid cgroup CPU quota")
        cpus = int(limit) / int(period) if limit != "max" else None
        stats = dict(line.split() for line in (group / "cpu.stat").read_text().splitlines())
        used, throttled = int(stats["usage_usec"]), int(stats.get("nr_throttled", 0))
        if min(used, throttled) < 0:
            raise ValueError("Invalid CPU counters")
        result.append((cpus, used, throttled))
    return result


def _sample(duration, reserve):
    groups = list(replay_queue._cgroups())
    before, start = _usage(groups), monotonic()
    sleep(duration)
    after, elapsed = _usage(groups), monotonic() - start
    if elapsed <= 0 or groups != list(replay_queue._cgroups()):
        raise ValueError("Invalid interval or changed cgroup during CPU sample")
    rates, headroom = [], []
    throttled = False
    for (old, u0, t0), (limit, u1, t1) in zip(before, after, strict=True):
        if old != limit or u1 < u0 or t1 < t0:
            raise ValueError("Changed quota or reset counters during CPU sample")
        rate = (u1 - u0) / (1e6 * elapsed)
        rates.append(rate)
        if limit is not None:
            headroom.append(limit - rate)
        throttled |= t1 > t0
    # The visible root can be unlimited. Its charges include sibling groups.
    if count := os.cpu_count():
        headroom.append(count - rates[-1])
    if not headroom:
        raise ValueError("No CPU limit available for the sample")
    return {
        "seconds": elapsed,
        "used_cpus": rates[0],
        "throttled": throttled,
        "spare_cpus": max(0, min(headroom) - reserve),
    }


def admission_sample(options):
    """One reading per group of jobs about to start. A failed reading blocks that group."""
    duration = getattr(options, "sample_seconds", 0)
    if not duration:
        return None
    try:
        sample = _sample(duration, options.reserve_cpus)
    except (OSError, ValueError, KeyError, OverflowError):
        return {"worker_cap": 0, "reason": "CPU counters unavailable or inconsistent"}
    return sample | {"worker_cap": 0 if sample["throttled"] else math.floor(sample["spare_cpus"])}


def inspect(options):
    replay_queue.validate_resources(options)
    seconds = options.sample_seconds
    sample = _sample(seconds, options.reserve_cpus) if seconds else None
    result = {"schema": "replay-capacity-v1", "dispatch_workers": 0}
    if options.pool is not None:
        pool = replay_pool.usage(options.pool, options.pool_cpus, options.pool_mib)
        result["pool"] = {"cpus": options.pool_cpus, "mib": options.pool_mib, **pool}
    try:
        limits = replay_queue.admission_limits(options)
        result["limits"] = limits
        n = replay_queue.capacity(
            limits,
            workers=options.workers,
            reserve_cpus=options.reserve_cpus,
            reserve_mib=options.reserve_mib,
            worker_mib=options.worker_mib,
        )
        if options.pool is not None:
            n = min(
                n,
                options.pool_cpus - pool["workers"],
                (options.pool_mib - pool["reserved_mib"]) // options.worker_mib,
            )
        if n < options.min_workers:
            result["blocked"] = f"Capacity allows {n} workers, need at least {options.min_workers}"
        else:
            result["dispatch_workers"] = n
    except replay_queue.MemoryPressure as exc:
        result["blocked"] = str(exc)
    if sample:
        spare = min(result["dispatch_workers"], math.floor(sample["spare_cpus"]))
        sample["additional_workers"] = 0 if sample["throttled"] or spare < options.min_workers else spare
        result["sample"] = sample
    return result
