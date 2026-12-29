"""Attribute elapsed device time to training launches with verified, durable saves."""

import math
from datetime import datetime
from itertools import pairwise

from .compare import read
from .data import sha
from .diagnostics import ledger


def _timestamp(value):
    if not isinstance(value, str) or (stamp := datetime.fromisoformat(value)).tzinfo is None:
        raise ValueError("Expected an absolute run timestamp")
    return stamp.timestamp()


def _interval(root, devices, start, end):
    info = read(root / "run.json")
    if info["status"] not in ("completed", "running"):
        return None
    launch = _timestamp(info.get("started_utc"))
    if launch >= end:
        return None
    done = info["status"] == "completed"
    finish = _timestamp(info.get("finished_utc")) if done else None
    if done and finish < launch:
        raise ValueError("Training finish predates launch")
    if done and finish < start:
        return None
    device = read(root / "environment.json")["variables"]["CUDA_VISIBLE_DEVICES"]
    if not isinstance(device, str) or not device.isdecimal() or int(device) not in devices:
        raise ValueError("Each training run requires one device in the monitored reservation")
    budget = info["budget_s"]
    if type(budget) not in (float, int) or not math.isfinite(budget) or budget <= 0:
        raise ValueError("Invalid training allowance")
    # This study stops on the trainer clock. The observer also measures setup and checkpoint I/O.
    # Only this pinned research recipe has an allowance beyond the training clock.
    if info.get("recipe") == "native6h":
        if (
            info.get("method") != "nablamimic"
            or info.get("timing_eligible") is not False
            or budget != 21600
            or info.get("observer_limit_s") != 22800
        ):
            raise ValueError("Invalid native observer allowance")
        budget = info["observer_limit_s"]
    checkpoint_log = root / "checkpoints.json"
    if not done and (not checkpoint_log.exists() or read(checkpoint_log) == []):
        return None
    records = ledger(root, budget)
    # Older manifests round UTC timestamps down to whole seconds.
    if done and launch + records[-1]["seconds"] > finish + 1:
        raise ValueError("A training save is later than the observer finish")
    selected = next((r for r in reversed(records) if launch + r["seconds"] <= end), None)
    if selected is None:
        return None
    if selected is not records[-1] and sha(root / "weights" / selected["file"]) != selected["sha256"]:
        raise ValueError("The last checkpoint before the cutoff changed")
    left, right = max(launch, start), launch + selected["seconds"]
    if right <= left:
        return None
    return int(device), (left - start, right - start, done and finish <= end)


def _coverage(intervals, a, b, n):
    finished = ongoing = 0
    finished_s = ongoing_s = 0.0
    for left, right, complete in intervals:
        dt = min(right, b) - max(left, a)
        if dt <= 0:
            continue
        if complete:
            finished_s += dt
            finished += 1
        else:
            ongoing_s += dt
            ongoing += 1
    total = (b - a) * n
    covered = finished_s + ongoing_s
    return {
        "completed_s": finished_s,
        "ongoing_s": ongoing_s,
        "unaccounted_s": total - covered,
        "covered_pct": 100 * covered / total,
        "completed_runs": finished,
        "ongoing_runs": ongoing,
    }


def attach(report, paths, devices, start, end):
    slots = {device: [] for device in devices}
    for path in paths:
        interval = _interval(path, slots, start, end)
        if interval:
            device, span = interval
            slots[device].append(span)
    for spans in slots.values():
        spans.sort()
        if any(a[1] > b[0] for a, b in pairwise(spans)):
            raise ValueError("Training intervals overlap on the same physical device")
    fleet = [span for group in slots.values() for span in group]
    for window in [report["overall"], *report["windows"]]:
        a, b = window["start_s"], window["end_s"]
        window["training"] = {
            "slots": [_coverage(v, a, b, 1) for v in slots.values()],
            "fleet": _coverage(fleet, a, b, len(slots)),
        }
