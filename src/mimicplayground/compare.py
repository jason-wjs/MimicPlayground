"""Paired, clip-level comparisons. Never average errors from different success sets."""

import json
import math
from pathlib import Path

import numpy as np
import yaml

from .catalog import for_evidence
from .evaluate import aggregate, save
from .sim import PROFILES

CONFIG = Path(__file__).with_name("boneseed_g1_h100_v1.yaml")
if not CONFIG.is_file():  # Source-only experiment snapshots keep the original configs directory.
    CONFIG = Path(__file__).resolve().parents[2] / "configs/protocols" / CONFIG.name
RULES = yaml.safe_load(CONFIG.read_text())
IDENTITY = ("protocol", "revision", "states", "fixture_sha256", "init", "xml_sha256", "mujoco", "ort")


def read(path):
    return json.loads(path.read_text())


def replay(path):
    """Rebuild the metrics from private evidence, checking the saved aggregate."""
    summary = read(path / "summary.json")
    return summary, checked_rows(path, summary)


def checked_rows(path, summary):
    """Verify clip measurements against the selection and reported aggregates."""
    rows = {}
    with (path / "clips.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            i = row.pop("id")
            if type(i) is not int or i in rows or set(row) != set(summary["profiles"]):
                raise ValueError("Duplicate ID or missing profile")
            for m in row.values():
                if (
                    type(m["failed"]) is not bool
                    or type(m["steps"]) is not int
                    or m["steps"] < 1
                    or not 0 < m["progress"] <= 1
                    or not m["failed"]
                    and m["progress"] != 1
                    or not 0 <= m["saturation"] <= 1
                    or (m["contact_pairs"] == 0) != (m["foot_slide_cm_s"] is None)
                    or any(v is not None and not math.isfinite(v) for v in m.values())
                ):
                    raise ValueError(f"Invalid measurements for clip {i}")
            rows[i] = row
    dataset = for_evidence(summary["scope"], summary["protocol"])
    if not rows or len(rows) != summary["count"] or min(rows) < 0 or max(rows) >= dataset.clips:
        raise ValueError("Invalid replay scope or protocol")
    for key, reported in summary["profiles"].items():
        actual = aggregate([row[key] for row in rows.values()])
        if summary["scope"] == dataset.scope and (
            len(rows) != dataset.clips
            or set(rows) != set(range(dataset.clips))
            or actual["steps"] > dataset.frames - dataset.clips
            or not actual["failed"]
            and actual["steps"] != dataset.frames - dataset.clips
        ):
            raise ValueError("Incomplete full replay")
        for metric, value in actual.items():
            if reported[metric] != value and (
                value is None
                or reported[metric] is None
                or not math.isclose(reported[metric], value, rel_tol=1e-10)
            ):
                raise ValueError(f"Aggregate differs for {key} {metric}")
    if "latency" in summary:
        latency = summary["latency"]
        samples = np.load(path / "latency_ms.npy", allow_pickle=False)
        if (
            samples.shape != (latency["samples"],)
            or len(samples) != summary["profiles"]["nominal"]["steps"]
            or not np.isfinite(samples).all()
            or samples.min() <= 0
            or not math.isclose(float(np.percentile(samples, 99)), latency["p99_ms"])
        ):
            raise ValueError("Latency differs from raw samples")
    return rows


def paired(a, b, profile):
    sets = [{i for i in rows if rows[i][profile]["failed"]} for rows in (a, b)]
    before, after = sets
    ids = sorted(a.keys() - before - after)
    contact = [i for i in ids if all(rows[i][profile]["foot_slide_cm_s"] is not None for rows in (a, b))]
    means = {}
    if ids:
        for label, rows in zip(("baseline", "candidate"), (a, b)):
            measured = aggregate([rows[i][profile] for i in ids])
            measured["foot_slide_cm_s"] = (
                float(np.mean([rows[i][profile]["foot_slide_cm_s"] for i in contact])) if contact else None
            )
            measured["contact_clips"] = len(contact)
            means[label] = measured
    return {
        "common_success": len(ids),
        "common_failed": sorted(before & after),
        "recovered": sorted(before - after),
        "lost": sorted(after - before),
        "paired": means,
    }


def _count(outcome):
    """Private comparisons hold ID lists. Public comparisons retain only counts."""
    return outcome if type(outcome) is int else len(outcome)


def regression(profiles, count):
    issues = []
    nominal = profiles["nominal"]
    if not nominal["common_failed"] and not nominal["recovered"] and nominal["lost"]:
        issues.append("lost_full_coverage")
    if not nominal["paired"]:
        return issues + ["no_common_success"]
    before, after = (nominal["paired"][k] for k in ("baseline", "candidate"))
    for key, margin in RULES["max_relative_increase"].items():
        if before[key] is None or after[key] is None or after[key] > before[key] * (1 + margin):
            issues.append(key)
    for key, margin in RULES["max_absolute_increase"].items():
        if key == "saturation":
            delta = after[key] - before[key]
        else:
            p = profiles[key.removesuffix("_failure_rate")]
            delta = (_count(p["lost"]) - _count(p["recovered"])) / count
        if delta > margin:
            issues.append(key)
    return issues


def improvements(profiles, count, before_time=None, after_time=None):
    """Require a material change in the same units as each protocol threshold."""
    rules = RULES["min_improvement"]
    wins = []
    for key, diff in profiles.items():
        common = _count(diff["common_failed"])
        before, after = common + _count(diff["recovered"]), common + _count(diff["lost"])
        delta = before - after
        if key == "nominal":
            if before and not after:
                wins.append("coverage")
            elif delta >= max(rules["failure_count"], before * rules["failure_fraction"]):
                wins.append("fewer_failures")
        elif delta > 0 and (
            delta / count >= rules["robust_success"] or delta >= before * rules["robust_failure_fraction"]
        ):
            wins.append(key)
    paired_metrics = profiles["nominal"]["paired"]
    if paired_metrics:
        a, b = paired_metrics["baseline"], paired_metrics["candidate"]
        for key, fraction, minimum in (
            ("mpjpe_mm", "mpjpe_fraction", rules["mpjpe_mm"]),
            ("target_rate_rad_s", "target_rate_fraction", 0),
            ("foot_slide_cm_s", "foot_slide_fraction", 0),
        ):
            if a[key] and b[key] is not None and a[key] - b[key] >= max(minimum, a[key] * rules[fraction]):
                wins.append(key)
    if before_time and after_time:
        t, u = (entry["time_to_coverage_s"] for entry in (before_time, after_time))
        if (
            t
            and u
            and t - u >= t * rules["speed_fraction"]
            and t - u > max(entry["resolution_s"] for entry in (before_time, after_time))
        ):
            wins.append("speed")
    return wins


def comparable(lhs, rhs, same_ids):
    keys = (*IDENTITY, "scope", "split", "ids_sha256", "index_sha256", "names_sha256")
    if any(lhs.get(k) != rhs.get(k) for k in keys) or not same_ids:
        raise ValueError("Different protocol or motion selection")
    profiles = set(lhs["profiles"])
    if profiles != set(rhs["profiles"]) or "nominal" not in profiles:
        raise ValueError("Comparison requires nominal and identical profiles")
    return profiles


def compare(baseline, candidate, out=None):
    lhs, a = replay(baseline)
    rhs, b = replay(candidate)
    profiles = comparable(lhs, rhs, a.keys() == b.keys())
    details = {p: paired(a, b, p) for p in PROFILES if p in profiles}
    result = {
        "scope": lhs["scope"],
        "count": len(a),
        "baseline_sha256": lhs["policy_sha256"],
        "candidate_sha256": rhs["policy_sha256"],
        "regressions": regression(details, len(a)) if profiles == set(PROFILES) else None,
        "profiles": details,
    }
    if out is None:
        return result
    out.parent.mkdir(exist_ok=True, parents=True)
    save(out, result)
    return {k: v for k, v in result.items() if k != "profiles"}
