"""Validate an anonymous reservation against its device and time breakdowns."""

import math
from itertools import pairwise

MEANS = ("utilization_pct", "busy_pct", "resident_pct", "power_w")
COUNTS = ("completed_runs", "ongoing_runs")
DURATIONS = ("completed_s", "ongoing_s", "unaccounted_s")


def _require(condition):
    if not condition:
        raise ValueError("Invalid device totals or non-public fields in the GPU reservation")


def _keys(data, *fields):
    _require(isinstance(data, dict) and data.keys() == set(fields))


def _count(value):
    return type(value) is int and value >= 0


def _number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _same(actual, expected):
    _require(math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-7))


def _samples(data, seconds):
    _keys(data, "observed_s", "missing_s", *MEANS, "peak_sampled_mib")
    n, gap = data["observed_s"], data["missing_s"]
    _require(_count(n) and _count(gap) and n + gap == seconds)
    if n:
        _require(_count(data["peak_sampled_mib"]) and all(_number(data[k]) for k in MEANS))
        _require(all(data[k] <= 100 for k in MEANS if k.endswith("_pct")))
    else:
        _require(all(data[k] is None for k in (*MEANS, "peak_sampled_mib")))


def _training(data, seconds):
    _keys(data, *DURATIONS, *COUNTS, "covered_pct")
    _require(all(_count(data[k]) for k in COUNTS))
    _require(all(_number(data[k]) for k in (*DURATIONS, "covered_pct")))
    for key, count in zip(DURATIONS[:2], COUNTS, strict=True):
        _require(bool(data[key]) == bool(data[count]))
    _same(sum(data[k] for k in DURATIONS), seconds)
    _same(data["covered_pct"], 100 * (data["completed_s"] + data["ongoing_s"]) / seconds)


def _check_samples(total, parts):
    n = total["observed_s"]
    _require(n == sum(p["observed_s"] for p in parts))
    live = [p for p in parts if p["observed_s"]]
    if live:
        _require(total["peak_sampled_mib"] == max(p["peak_sampled_mib"] for p in live))
        for key in MEANS:
            _same(total[key], sum(p[key] * p["observed_s"] for p in live) / n)


def _check_training(total, parts, *, over_time):
    for key in DURATIONS:
        _same(total[key], sum(p[key] for p in parts))
    for key in COUNTS:
        counts = [p[key] for p in parts]
        # A run on one device can straddle a time boundary, at most one per boundary.
        bridges = sum(bool(a and b) for a, b in pairwise(counts)) if over_time else 0
        _require(sum(counts) - bridges <= total[key] <= sum(counts))


def _window(w, devices, start):
    _keys(w, "start_s", "end_s", "slots", "fleet", "training")
    _require(_count(w["start_s"]) and w["start_s"] == start and _count(w["end_s"]) and w["end_s"] > start)
    seconds = w["end_s"] - start
    _keys(w["training"], "slots", "fleet")
    for group, validate in [(w, _samples), (w["training"], _training)]:
        _require(isinstance(group["slots"], list) and len(group["slots"]) == devices)
        for slot in group["slots"]:
            validate(slot, seconds)
        validate(group["fleet"], seconds * devices)
    _check_samples(w["fleet"], w["slots"])
    _check_training(w["training"]["fleet"], w["training"]["slots"], over_time=False)
    return w["end_s"]


def checked(report):
    """Require the public gpu-window-v1 fields with a ledger. Host counters are optional."""
    fields = ["schema", "devices", "period_s", "duration_s", "overall", "windows"]
    if isinstance(report, dict) and "host" in report:
        fields.append("host")
    _keys(report, *fields)
    _require(report["schema"] == "gpu-window-v1")
    _require(all(_count(report[k]) and report[k] for k in ("devices", "period_s", "duration_s")))
    devices, duration = report["devices"], report["duration_s"]
    overall, windows = report["overall"], report["windows"]
    _require(isinstance(windows, list) and windows)
    _require(_window(overall, devices, 0) == duration and overall["fleet"]["observed_s"])
    cursor = 0
    for w in windows:
        cursor = _window(w, devices, cursor)
    _require(cursor == duration)
    for i in range(devices):
        _check_samples(overall["slots"][i], [w["slots"][i] for w in windows])
        _check_training(
            overall["training"]["slots"][i], [w["training"]["slots"][i] for w in windows], over_time=True
        )
    if "host" in report:
        host = report["host"]
        _keys(host, "span_s", "cpu_cores", "peak_anon_bytes", "oom", "oom_kill")
        _require(all(_count(host[k]) for k in ("span_s", "peak_anon_bytes", "oom", "oom_kill")))
        _require(0 < host["span_s"] <= duration and _number(host["cpu_cores"]))
    return report
