"""Summarize a reservation from private, timestamped NVIDIA samples without publishing IDs."""

import argparse
import csv
import json
import math
from datetime import datetime
from itertools import pairwise
from pathlib import Path


def _samples(path, devices):
    slots = {device: [] for device in devices}
    with path.open() as f:
        for row in csv.reader(f):
            stamp, index, util, used, power = row
            t, device, pct, mib = map(int, (stamp, index, util, used))
            watts = float(power)
            if min(t, device, mib, pct) < 0 or pct > 100 or not math.isfinite(watts) or watts < 0:
                raise ValueError("Invalid GPU sample")
            if device in slots:
                samples = slots[device]
                if samples and samples[-1][0] >= t:
                    raise ValueError("Expected increasing timestamps for each GPU")
                samples.append((t, pct, mib, watts))
    return list(slots.values())


def _stats(samples, seconds):
    measured = sum(dt for dt, *_ in samples)

    def weighted(fn):
        return sum(dt * fn(u, m, p) for dt, u, m, p in samples) / measured if measured else None

    return {
        "observed_s": measured,
        "missing_s": seconds - measured,
        "utilization_pct": weighted(lambda u, m, p: u),
        "busy_pct": weighted(lambda u, m, p: 100 * int(u >= 80)),
        "resident_pct": weighted(lambda u, m, p: 100 * int(m >= 1024)),
        "power_w": weighted(lambda u, m, p: p),
        "peak_sampled_mib": max((m for _, _, m, _ in samples), default=None),
    }


def training_samples(path, info, environment, seconds, period=15):
    """Measure only the device samples taken between launch and checkpoint durability."""
    index = environment["variables"]["CUDA_VISIBLE_DEVICES"]
    if not isinstance(index, str) or not index.isdecimal():
        raise ValueError("Expected one physical device index for training telemetry")
    launch = datetime.fromisoformat(info["started_utc"])
    if launch.tzinfo is None or period < 1 or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Expected an absolute training clock and positive durations")
    start = launch.timestamp()
    end = start + seconds
    (slot,) = _samples(path, [int(index)])
    if not slot or slot[0][0] > start or slot[-1][0] < end:
        return None
    samples = [
        (min(other[0], end, t + period + 1) - t, u, m, w)
        for (t, u, m, w), other in pairwise(slot)
        if start <= t < end
    ]
    if not samples:
        return None
    stats = _stats(samples, seconds)
    return {
        "period_s": period,
        "samples": len(samples),
        **{k: stats[k] for k in ("observed_s", "utilization_pct", "peak_sampled_mib", "power_w")},
    }


def _window(slots, start, end):
    dt = end - start
    return {
        "start_s": start,
        "end_s": end,
        "slots": [_stats(s, dt) for s in slots],
        "fleet": _stats([sample for s in slots for sample in s], dt * len(slots)),
    }


def host_stats(path, start, end):
    """Use only the overlap with the CPU counter trace. Refuse cgroup restarts."""
    points = []
    with path.open() as f:
        for line in f:
            values = list(map(int, line.split()))
            if any(n < 0 for n in values):
                raise ValueError("Unexpected negative cgroup sample")
            stamp, anon, _, _, _, usage, _, oom, kills, _, _ = values
            if start <= stamp <= end:
                if points:
                    prev = points[-1]
                    if stamp <= prev[0] or usage < prev[1] or oom < prev[2] or kills < prev[3]:
                        raise ValueError("Cgroup reset or out-of-order counter")
                points.append((stamp, usage, oom, kills, anon))
    if len(points) < 2:
        raise ValueError("At least two overlapping host samples are required")
    a, b = points[0], points[-1]
    dt = b[0] - a[0]
    return {
        "span_s": dt,
        "cpu_cores": (b[1] - a[1]) / 1e6 / dt,
        "peak_anon_bytes": max(x[-1] for x in points),
        "oom": b[2] - a[2],
        "oom_kill": b[3] - a[3],
    }


def summarize(path, devices, *, period=15, bucket=3600, start=None, end=None, host=None, runs=None):
    """Project each sample forward until the next reading or one period plus 1 s."""
    if not devices or len(set(devices)) != len(devices) or min(devices) < 0 or min(period, bucket) <= 0:
        raise ValueError("Expected unique GPU indices and positive sampling and reporting intervals")
    slots = _samples(path, devices)
    if not any(slots):
        raise ValueError("No measurements for the requested devices")
    if start is None:
        start = min(s[0][0] for s in slots if s)
    if end is None:
        end = max(s[-1][0] for s in slots if s)
    duration = end - start
    if duration <= 0:
        raise ValueError("Expected a positive observation window")
    bins = {}
    for j, samples in enumerate(slots):
        for i, (t, u, m, p) in enumerate(samples):
            limit = samples[i + 1][0] if i + 1 < len(samples) else end
            a = max(t, start) - start
            b = min(limit, t + period + 1, end) - start
            while a < b:
                key = a // bucket * bucket
                cut = min(b, key + bucket)
                if key not in bins:
                    bins[key] = [[] for _ in slots]
                bins[key][j].append((cut - a, u, m, p))
                a = cut
    if not bins:
        raise ValueError("No samples overlap this interval")
    empty = [[] for _ in slots]
    all_slots = [[v for s in bins.values() for v in s[i]] for i in range(len(slots))]
    summary = {
        "schema": "gpu-window-v1",
        "period_s": period,
        "duration_s": duration,
        "devices": len(slots),
        "overall": _window(all_slots, 0, duration),
        "windows": [
            _window(bins.get(t, empty), t, min(t + bucket, duration)) for t in range(0, duration, bucket)
        ],
    }
    if host:
        summary["host"] = host_stats(host, start, end)
    if runs:
        from .gpu_ledger import attach

        attach(summary, runs, devices, start, end)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--devices", nargs="+", type=int, required=True)
    p.add_argument("--period", type=int, default=15, help="Sampling period in seconds")
    p.add_argument("--bucket", type=int, default=3600, help="Output interval in seconds")
    p.add_argument("--start", type=int, help="Inclusive Unix second")
    p.add_argument("--end", type=int, help="Exclusive Unix second")
    p.add_argument("--host", type=Path, help="Optional cgroup counter log for the same reservation")
    p.add_argument("--runs", type=Path, nargs="+", help="Training runs on the monitored physical devices")
    print(json.dumps(summarize(**vars(p.parse_args())), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
