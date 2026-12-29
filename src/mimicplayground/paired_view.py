"""Check public Paired-304K counts and expose a small subset for offline comparisons."""

import math
import re
from collections import Counter

from .compare import read
from .paired import COUNTS, HELDOUT, HELDOUT_SHA, TRAIN_SHA
from .paired_replay import NUMERICAL
from .paired_results import COUNT, MEASURES, OUTCOMES, REPLAY
from .paired_train import simulation_capacity
from .robots import ROBOTS

TRAIN = sum(COUNTS.values())


def _count(x, limit):
    if type(x) is not int or not 0 <= x <= limit:
        raise ValueError("Invalid cross-robot count")
    return x


def _number(x):
    if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
        raise ValueError("Expected a non-negative measurement")
    return x


def _audit(data):
    if (
        data["version"] != "paired304k-v1"
        or data["selection_sha256"] != TRAIN_SHA
        or data["heldout_sha256"] != HELDOUT_SHA
        or data["control_hz"] != 50
        or data["train"]["clips"] != TRAIN
        or data["heldout"]["clips"] != COUNT
        or data["train"]["subsets"] != COUNTS
        or data["heldout"]["subsets"] != HELDOUT
        or set(data["robots"]) != {r.alias for r in ROBOTS}
    ):
        raise ValueError("Expected the Paired-304K data audit")
    out = []
    for r in ROBOTS:
        row = data["robots"][r.alias]
        if (
            row["robot"] != r.name
            or row["protocol"] != r.protocol
            or row["closed_chain"] is not r.closed_chain
        ):
            raise ValueError("Robot and model disagree")
        for split, n in [("train", TRAIN), ("heldout", COUNT)]:
            s = row[split]
            steps = s["steps"]
            if (
                type(steps) is not int
                or steps < n
                or s["clips"] != n
                or s["frames_50hz"] != steps + n
                or not math.isclose(_number(s["hours"]), steps / 50 / 3600)
                or not math.isclose(
                    _number(s["relative_to_g1"]), steps / data["robots"]["g1"][split]["steps"]
                )
            ):
                raise ValueError("Inconsistent control duration")
        out.append(
            {
                "robot": r.alias,
                "train_steps": row["train"]["steps"],
                "hours": row["train"]["hours"],
                "heldout_targets": row["heldout"]["frames_50hz"],
                "unique": _count(row["train"]["distinct_poses"], TRAIN),
            }
        )
    return out


def _profile(p, total, common):
    done = _count(p["completed"], COUNT)
    stops = _count(p.get("numerical_stops"), COUNT)
    fallen = _count(p["fell"], COUNT)
    warnings = p.get("warning_counts")
    steps = _count(p["completed_steps"], total)
    fraction = steps / total
    if (
        p["clips"] != COUNT
        or p["total_steps"] != total
        or done + fallen + stops != COUNT
        or not isinstance(warnings, dict)
        or any(k not in NUMERICAL or not _count(v, COUNT) for k, v in warnings.items())
        or sum(warnings.values()) != stops
        or not math.isclose(_number(p["step_fraction"]), fraction)
        or not done / COUNT <= _number(p["completion_macro"]) <= 1
        or common > done
        or (done == COUNT) != (steps == total)
        or (p["common_mean"] is None) != (common == 0)
    ):
        raise ValueError("Incorrect held-out coverage or shared-success count")
    metrics = {key: _number(p["common_mean"][key]) for key in MEASURES} if common else None
    if metrics and metrics["torque_sat_ratio"] > 1:
        raise ValueError("Invalid torque saturation")
    return {
        "completed": done,
        "numerical_stops": stops,
        "fell": fallen,
        "total_steps": total,
        "completed_steps": steps,
        "step_fraction": fraction,
        "completion_macro": p["completion_macro"],
        "common": metrics,
    }


def _trial(raw, r, targets, common, trained):
    if raw["protocol"] != r.protocol or set(raw["profiles"]) != (
        {"native"} if r.alias == "g1" else {"native", "g1_duration"}
    ):
        raise ValueError("Mismatched morphology or replay profiles")
    native = _profile(raw["profiles"]["native"], targets[r.alias], common)
    result = {"robot": r.alias, "native": native, "g1_duration": native, "lost": 0, "recovered": 0}
    if trained:
        if (
            raw["updates"] != 12000
            or raw.get("simulation_capacity") != simulation_capacity(r)
            or _number(raw["checkpoint_s"]) <= 0
            or _number(raw["onnx_max_abs_err"]) >= 1e-4
        ):
            raise ValueError("Expected a complete Stage 1 training run and verified ONNX export")
        result["checkpoint_s"] = raw["checkpoint_s"]
    if r.alias != "g1":
        matched = _profile(raw["profiles"]["g1_duration"], targets["g1"], common)
        change = raw["duration_change"]
        both, lost, recovered, failed = (
            _count(change[k], COUNT) for k in ("both_completed", "lost", "recovered", "both_failed")
        )
        if (
            both < common
            or both + lost + recovered + failed != COUNT
            or both + lost != native["completed"]
            or both + recovered != matched["completed"]
        ):
            raise ValueError("Inconsistent matched-duration outcomes")
        result.update(g1_duration=matched, lost=lost, recovered=recovered)
    return result


def _patterns(data, pairs, seeds, common):
    """Validate all five marginals, both duration changes and the shared intersection."""
    result = {}
    for observation in data:
        seed, counts = observation["seed"], observation["counts"]
        if (
            (seed is not None and type(seed) is not int)
            or seed not in seeds
            or seed in result
            or any(not re.fullmatch("[01]{5}", k) or not _count(n, COUNT) for k, n in counts.items())
            or sum(counts.values()) != COUNT
        ):
            raise ValueError("Invalid joint completion counts")
        for i, (robot, profile) in enumerate(OUTCOMES):
            row = pairs[seed, robot]
            total = sum(n for flags, n in counts.items() if flags[i] == "1")
            if total != row["profiles"][profile]["completed"]:
                raise ValueError("Joint completion counts disagree with individual results")
            if profile == "g1_duration":
                native = OUTCOMES.index((robot, "native"))
                both = sum(n for flags, n in counts.items() if flags[native] == flags[i] == "1")
                if both != row["duration_change"]["both_completed"]:
                    raise ValueError("Joint completion counts disagree with the duration change")
        native, matched = Counter(), Counter()
        for flags, n in counts.items():
            native[flags[:3]] += n
            matched[flags[0] + flags[3:]] += n
        result[seed] = {
            "native": dict(native),
            "g1_duration": dict(matched),
            "both": counts.get("11111", 0),
            "joint": counts,
        }
    if set(result) != seeds:
        raise ValueError("Missing robot outcomes for a seed")
    totals = [row["both"] for row in result.values()]
    if not sum(totals) - (len(totals) - 1) * COUNT <= common <= min(totals):
        raise ValueError("Impossible intersection across seeds and durations")
    return result


def _across_seeds(data, patterns, common):
    """Check every within-seed outcome before counting repeated completions and failures."""
    seeds = sorted(patterns)
    if (
        len(seeds) < 2
        or not isinstance(data, dict)
        or set(data) != {"seeds", "counts"}
        or data["seeds"] != seeds
        or any(type(s) is not int for s in data["seeds"])
        or not isinstance(data["counts"], dict)
    ):
        raise ValueError("Expected joint outcomes for the same ordered seeds")
    counts = data["counts"]
    width = len(OUTCOMES)
    size = width * len(seeds)
    if (
        any(len(k) != size or set(k) - {"0", "1"} or not _count(v, COUNT) for k, v in counts.items())
        or sum(counts.values()) != COUNT
        or counts.get("1" * size, 0) != common
    ):
        raise ValueError("Invalid intersection across seeds")
    for i, seed in enumerate(seeds):
        projected = Counter()
        for bits, n in counts.items():
            projected[bits[i * width : (i + 1) * width]] += n
        if projected != patterns[seed]["joint"]:
            raise ValueError("Cross-seed counts disagree with a playback trial")

    result = {"seeds": seeds}
    for duration, columns in (("native", (0, 1, 2)), ("g1_duration", (0, 3, 4))):
        summary = {"all": 0, "none": 0}
        for r in ROBOTS:
            summary[r.alias] = [0, 0, 0]
        for bits, n in counts.items():
            across = [set(bits[i::width]) for i in columns]
            for r, outcomes in zip(ROBOTS, across, strict=True):
                # Every seed completed, mixed outcomes, or no seed completed.
                index = 1 if len(outcomes) > 1 else (0 if "1" in outcomes else 2)
                summary[r.alias][index] += n
            if all(v == {"1"} for v in across):
                summary["all"] += n
            if all(v == {"0"} for v in across):
                summary["none"] += n
        result[duration] = summary
    return result


def _cohort(d, targets):
    recipe = d["recipe"]
    if (
        d["schema"] != "paired-results-v1"
        or d["diagnostic_only"] is not True
        or d["source_sha256"] != HELDOUT_SHA
        or d["evaluation"] != REPLAY
        or recipe not in ("stage1", "standing-pd")
        or d["clips"] != COUNT
        or not d["runs"]
    ):
        raise ValueError("Expected an unranked Paired-304K result")
    trained = recipe == "stage1"
    common = _count(d["common_completed"], COUNT)
    pairs = {(row["seed"], row["robot"]): row for row in d["runs"]}
    seeds = {seed for seed, _ in pairs}
    if (
        len(pairs) != len(d["runs"])
        or set(pairs) != {(seed, r.alias) for seed in seeds for r in ROBOTS}
        or (not trained and seeds != {None})
        or trained
        and (any(type(s) is not int or s < 0 for s in seeds) or 0 in seeds and len(seeds) > 1)
    ):
        raise ValueError("Use all three robots for each seed and separate calibration")
    patterns = _patterns(d["success_patterns"], pairs, seeds, common) if "success_patterns" in d else {}
    repeats = _across_seeds(d["across_seeds"], patterns, common) if "across_seeds" in d else None
    for seed in sorted(seeds):
        yield {
            "seed": seed,
            "recipe": recipe,
            **({"outcomes": patterns[seed]} if patterns else {}),
            **({"repeats": repeats} if repeats else {}),
            "common": common,
            "policies": len(pairs),
            "rows": [_trial(pairs[seed, r.alias], r, targets, common, trained) for r in ROBOTS],
        }


def series(paths):
    if not paths:
        return None
    if len(paths) < 2:
        raise ValueError("Supply the Paired-304K audit followed by at least one result")
    data = read(paths[0])
    robots = _audit(data)
    targets = {r["robot"]: r["heldout_targets"] for r in robots}
    trials = [entry for path in paths[1:] for entry in _cohort(read(path), targets)]
    if len({t["seed"] for t in trials}) != len(trials):
        raise ValueError("Duplicate Paired-304K comparison")
    trials.sort(key=lambda r: (r["seed"] is None, r["seed"] == 0, r["seed"]))
    return {
        "train": TRAIN,
        "heldout": COUNT,
        "recordings": _count(data["heldout"]["recordings"], COUNT),
        "robots": robots,
        "trials": trials,
    }
