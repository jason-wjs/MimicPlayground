"""Audit the wall time MimicNow spends screening its library during training."""

import math
import re
from statistics import median

from .catalog import BONES, FULL
from .nominations import valid_digest
from .transfer_view import measurement

SCHEMA = "mimicnow-library-time-v1"
SCOPES = (BONES.scope, FULL.scope)
BUDGET = 3600
SCHEDULE = re.compile(r"state schedule: t1 = (\d+\.\d) s ")
START = re.compile(r"screen evidence from (\d+\.\d) s ")
SCREEN = re.compile(r"screen evidence at (\d+) s: (\d+\.\d) s, ")
EXAM = re.compile(r"world-model exam (\d+) at (\d+) s \((\d+\.\d) s\): ")


def _check(values, t0, t1, trainer):
    if not 0 < measurement(t0) <= measurement(t1) < measurement(trainer) <= BUDGET:
        raise ValueError("Invalid MimicNow training schedule")
    if not isinstance(values, list) or not values:
        raise ValueError("Expected an ordered series of library checks")
    ends = {}
    for event in values:
        if not isinstance(event, list) or len(event) != 3:
            raise ValueError("Expected one completion time and duration per check")
        phase, end, seconds = event
        if (
            phase not in ("screen", "exam")
            or type(end) is not int
            or end > trainer + 0.5
            or measurement(seconds) <= 0
            or round(seconds, 1) != seconds
            or phase == "screen"
            and ("exam" in ends or end > t1 + 0.5)
        ):
            raise ValueError("Unexpected MimicNow library check")
        # The trainer logs integral completion seconds and durations to 0.1 s.
        if phase in ends:
            # The next check is scheduled 60 s after the last completion.
            if end - seconds < ends[phase] + 60 - 1.05:
                raise ValueError("Overlapping library checks or incorrect cadence")
        elif end - seconds < (t0 if phase == "screen" else t1) - 0.55:
            raise ValueError("Check starts before the corresponding curriculum phase")
        ends[phase] = end
    if set(ends) != {"screen", "exam"}:
        raise ValueError("Missing screen or world-model examination")


def events(log, t0, t1, trainer):
    """Keep only timings. The trainer's predicted falls have no CPU coverage meaning."""
    values, rounds, markers = [], 0, {}
    for line in log.splitlines():
        if line.startswith(("screen evidence from", "state schedule:")):
            key, pattern = ("t0", START) if line.startswith("screen") else ("t1", SCHEDULE)
            match = pattern.match(line)
            if key in markers or not match or (key == "t1") != ("t0" in markers):
                raise ValueError("Missing or inconsistent MimicNow schedule markers")
            markers[key] = float(match[1])
        elif line.startswith("screen evidence"):
            match = SCREEN.match(line)
            if not match or set(markers) != {"t0"}:
                raise ValueError("Malformed early screening interval")
            values.append(["screen", int(match[1]), float(match[2])])
        elif line.startswith("world-model exam"):
            match = EXAM.match(line)
            rounds += 1
            if not match or int(match[1]) != rounds or "t1" not in markers:
                raise ValueError("Malformed or nonconsecutive world-model examination")
            values.append(["exam", int(match[2]), float(match[3])])
    _check(values, t0, t1, trainer)
    if not math.isclose(markers["t0"], t0, abs_tol=0.05) or not math.isclose(markers["t1"], t1, abs_tol=0.05):
        raise ValueError("Log and trainer schedule disagree")
    return values


def _summarize(row):
    trainer = row["trainer_s"]
    _check(row["events"], row["t0_s"], row["t1_s"], trainer)
    rate = measurement(row["median_logged_iters_s"])
    peak = row["peak_allocated_bytes"]
    if not rate or type(peak) is not int or peak <= 0 or trainer > row["checkpoint_s"]:
        raise ValueError("Invalid training speed, memory consumption or save time")
    exam = [d for k, _, d in row["events"] if k == "exam"]
    screen = [d for k, _, d in row["events"] if k == "screen"]
    return {
        "exams": len(exam),
        "exam_s": round(sum(exam), 1),
        "median_s": median(exam),
        "screen_s": round(sum(screen), 1),
        "rate": rate,
        "peak": peak,
        "t1": row["t1_s"],
        "timeline": row["events"],
    }


def checked(raw, endpoints):
    if (
        raw.get("schema") != SCHEMA
        or raw["method"] != "mimicnow"
        or raw["budget_s"] != BUDGET
        or raw["diagnostic_only"] is not True
        or not raw["rows"]
    ):
        raise ValueError("Expected one-hour MimicNow clock evidence")
    result = {}
    fields = ("checkpoint_s", "updates", "checkpoint_sha256", "policy_sha256")
    for row in raw["rows"]:
        seed, scope = row["seed"], row["training_set"]
        if (
            type(seed) is not int
            or scope not in SCOPES
            or scope in result.setdefault(seed, {})
            or type(row["updates"]) is not int
            or not all(valid_digest(row[k]) for k in fields[2:])
        ):
            raise ValueError("Invalid or duplicate training clock")
        matches = [
            r
            for r in endpoints["rows"]
            if r["method"] == "mimicnow" and r["seed"] == seed and r["training_set"] == scope
        ]
        if not matches or any(row[k] != r[k] for k in fields for r in matches):
            raise ValueError("Clock evidence belongs to a different final policy")
        result[seed][scope] = _summarize(row)
    if sorted(result) != endpoints["seeds_by_method"]["mimicnow"][: len(result)] or any(
        set(sides) != set(SCOPES) for sides in result.values()
    ):
        raise ValueError("Expected complete time breakdowns for paired seeds")
    return result
