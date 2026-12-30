"""Cross-check released tables, policy comparisons and the offline explorer using public data."""

import math
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from . import boards, dashboard, full, quality, replay_archive, report
from .catalog import BONES, for_scope
from .compare import CONFIG, RULES, improvements, read, regression
from .data import sha
from .nominations import valid_digest
from .sim import PROFILES

DOWNLOADS = ("dataset_manifest.json", "paired.json", "pareto.json", "fixed_budget.csv", "speedrun.csv")


def _number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _rollout(row, spec):
    count, limit = spec.clips, spec.frames - spec.clips
    for prefix in ("", "delay20_", "dr_"):
        steps, progress, failed = (row[prefix + k] for k in ("steps", "progress", "failed"))
        if (
            type(steps) is not int
            or not count <= steps <= limit
            or not _number(progress)
            or not 0 < progress <= 1
            or not failed
            and (steps != limit or progress != 1)
            or not _number(row[prefix + "mpjpe_mm"])
        ):
            raise ValueError("Invalid steps, progress or error in full replay")
    if (
        not math.isclose(row["dr_drop_pp"], (row["dr_failed"] - row["failed"]) * 100 / count, abs_tol=1e-12)
        or type(row["contact_clips"]) is not int
        or not 0 <= row["contact_clips"] <= count
        or ("p99_ms" in row and (not _number(row["p99_ms"]) or not row["p99_ms"]))
        or not _number(row["saturation"])
        or row["saturation"] > 1
    ):
        raise ValueError("Inconsistent full replay metrics")


def frontier(data):
    """Recompute dominance over every public eligible final and earlier policy."""
    final = {r["run"]: r for r in data["fixed_budget"]}
    candidates = {(k, r["seconds"]): r for k, r in final.items() if not r["failed"]}
    actual = set()
    for p in data["pareto"]:
        key = p["run"], p["seconds"]
        last = final[p["run"]]
        if key in actual or p["failed"] or p["seconds"] >= last["seconds"] and p != last:
            raise ValueError("Duplicate or inconsistent frontier point")
        candidates[key] = p
        actual.add(key)
    expected = {
        k for k, r in candidates.items() if not any(boards.dominates(a, r) for a in candidates.values())
    }
    if actual != expected:
        raise ValueError("Published frontier disagrees with the visible policies")


def _outcomes(profile, before, after, count):
    shared, failed, lost, recovered = (
        profile[k] for k in ("common_success", "common_failed", "lost", "recovered")
    )
    if (
        any(type(v) is not int or v < 0 for v in (shared, failed, lost, recovered))
        or shared + failed + lost + recovered != count
        or failed + recovered != before
        or failed + lost != after
        or set(profile["paired"]) != ({"baseline", "candidate"} if shared else set())
    ):
        raise ValueError("Inconsistent motion totals in paired.json")
    if not shared:
        return
    a, b = (profile["paired"][k] for k in ("baseline", "candidate"))
    for side in (a, b):
        if (
            type(side["contact_clips"]) is not int
            or not 0 <= side["contact_clips"] <= shared
            or type(side["steps"]) is not int
            or side["steps"] < shared
            or side["success"] != 1
            or side["progress"] != 1
            or side["failed"] != 0
            or any(not _number(v) for k, v in side.items() if k != "foot_slide_cm_s" or side["contact_clips"])
            or (side["foot_slide_cm_s"] is None) != (side["contact_clips"] == 0)
            or side["saturation"] > 1
        ):
            raise ValueError("Invalid common-success measurements in paired.json")
    if any(a[k] != b[k] for k in ("steps", "contact_clips")):
        raise ValueError("Unequal shared denominators in paired.json")


def _pairs(data, baseline, pairs):
    fixed = {(r["method"], r["seed"]): r for r in data["fixed_budget"]}
    speed = {r["run"]: r for r in data["speedrun"]}
    if baseline is not None and any((baseline, seed) not in fixed for _, seed in fixed):
        raise ValueError("Missing baseline for a published seed")
    expected = {(m, s) for m, s in fixed if baseline and m != baseline}
    seen = set()
    for method, records in pairs.items():
        trials = records["seeds"]
        decision = report.decisions(trials)
        if not trials or records != decision or records["eligible"] is not decision["eligible"]:
            raise ValueError("Inconsistent recommendation in paired.json")
        for trial in trials:
            seed = trial["seed"]
            key = method, seed
            if type(seed) is not int or key not in expected or key in seen:
                raise ValueError("Unexpected method or seed in paired.json")
            seen.add(key)
            a, b = fixed[baseline, seed], fixed[key]
            profiles = trial["profiles"]
            if (
                set(profiles) != set(PROFILES)
                or type(trial["failed"]) is not int
                or trial["failed"] != b["failed"]
            ):
                raise ValueError("Mismatched policy or conditions in paired.json")
            for name in PROFILES:
                field = "failed" if name == "nominal" else name + "_failed"
                _outcomes(profiles[name], a[field], b[field], b["count"])
            wins = improvements(profiles, b["count"], speed[a["run"]], speed[b["run"]])
            issues = regression(profiles, b["count"])
            if b["p99_ms"] >= RULES["latency_limit_ms"]:
                issues.append("p99_ms")
            if trial["improved"] != wins or trial["regressions"] != issues:
                raise ValueError("Inconsistent thresholds in paired.json")
    if seen != expected:
        raise ValueError("Missing matched policies in paired.json")
    return len(seen)


def _traces(data, manifest, dev):
    """An optional checkpoint history can independently establish first-pass times."""
    fixed = {r["run"]: r for r in data["fixed_budget"]}
    count = 0
    for row in data["speedrun"]:
        last = fixed[row["run"]]
        if data.get("gates") and not row.get("quality"):
            raise ValueError("Release lacks a quality checkpoint history")
        if any(row[k] != last[k] for k in ("method", "seed")):
            raise ValueError("Speedrun identity differs from the fixed-budget policy")
        item = dev.get((data["scope"], last["recipe"], last["method"], last["seed"]))
        if not item or not item.get("nominal_trace"):
            continue
        trace = item["nominal_trace"]
        if row.get("quality"):
            quality.match_trace(row["quality"], trace)
        proof = manifest["runs"][last["run"]]
        if (
            any(
                item[k] != proof[k]
                for k in ("checkpoint_sha256", "policy_sha256", "upstream", "adapter_sha256")
            )
            or trace[-1]["seconds"] != last["seconds"]
            or not trace[-1]["full_nominal"]
            or trace[-1]["failure_floor"] != last["failed"]
        ):
            raise ValueError("Nominal history differs from the ranked policy")
        levels = boards.trace_levels(trace, data["scope"])
        if row["milestones"] != {
            k: {s: v[s] for s in ("seconds", "observed_s", "status")} for k, v in levels.items()
        }:
            raise ValueError("Speedrun milestone differs from nominal history")
        when = levels["100"]["seconds"]
        prior = max((p["seconds"] for p in trace if when and p["seconds"] < when), default=0)
        if row["resolution_s"] != (when - prior if when else None):
            raise ValueError("Speedrun resolution differs from nominal history")
        count += 1
    return count


@dataclass(frozen=True)
class VerifiedCohort:
    group: dict
    manifest: dict
    data: dict
    pairs: dict
    counts: dict


def verified_cohort(path, tmp, dev):
    """Use the same CSV emitter as the publisher to check every field and row."""
    data = read(path)
    directory = path.with_suffix("")
    for name in DOWNLOADS:
        if not (directory / name).is_file():
            raise ValueError(f"Missing {name}")
    for name, rows in (
        ("fixed_budget", data["fixed_budget"]),
        ("speedrun", [report.speed_row(r) for r in data["speedrun"]]),
    ):
        output = tmp / f"{name}.csv"
        report.write_csv(output, rows)
        if output.read_bytes() != (directory / output.name).read_bytes():
            raise ValueError(f"Mismatch in {output.name}")
    if read(directory / "pareto.json") != data["pareto"]:
        raise ValueError("Mismatch in pareto.json")
    spec = for_scope(data["scope"])
    manifest = read(directory / "dataset_manifest.json")
    fields = full.manifest_fields(spec) | {
        "milestones": spec.milestones,
        "quality_gates": data["gates"],
        "rules_sha256": sha(CONFIG),
        "budget_s": RULES["budget_s"],
    }
    if spec is BONES and manifest.get("revision") == BONES.revision:
        # The public archive has the same ordered motion names as v003, but
        # it is a separate build and cannot inherit the local array hashes.
        fields["revision"] = BONES.revision
        del fields["states"], fields["fixture_sha256"]
    if any(manifest.get(k) != v for k, v in fields.items()) or not all(
        valid_digest(manifest.get(k)) for k in ("xml_sha256", "states", "fixture_sha256")
    ):
        raise ValueError("Protocol mismatch in dataset_manifest.json")
    for record in manifest["runs"].values():
        if (
            not all(
                valid_digest(record.get(k)) for k in ("adapter_sha256", "checkpoint_sha256", "policy_sha256")
            )
            or not _number(record.get("replay_s"))
            or not record["replay_s"]
            or not record.get("upstream")
        ):
            raise ValueError("Invalid final policy in dataset_manifest.json")
    for row in data["fixed_budget"] + data["pareto"]:
        _rollout(row, spec)
    group = dashboard.load_group(path)
    if group["cohort"] != path.stem:
        raise ValueError("Unexpected calibration or comparison cohort")
    frontier(data)
    pairs = read(directory / "paired.json")
    counts = {
        "frontier_points": len(data["pareto"]),
        "replay_snapshots": replay_archive.check_receipt(
            path.with_name(path.stem + "-replays.json"), manifest["runs"]
        ),
        "verified_traces": _traces(data, manifest, dev),
        "seed_pairs": _pairs(data, manifest["baseline"], pairs),
    }
    return VerifiedCohort(group, manifest, data, pairs, counts)


def verify(root):
    inputs = dashboard.release_inputs(root)
    dev = {}
    for path in inputs["diagnostics"]:
        data = read(path)
        for row in data["runs"]:
            dev[data["scope"], row["recipe"], row["method"], row["seed"]] = row
    counts = {}
    with TemporaryDirectory() as temp:
        for i, path in enumerate(inputs["paths"]):
            scratch = Path(temp) / str(i)
            scratch.mkdir()
            for k, n in verified_cohort(path, scratch, dev).counts.items():
                counts[k] = counts.get(k, 0) + n
        explorer = Path(temp) / "index.html"
        result = dashboard.build(out=explorer, **inputs)
        published = root / "index.html"
        if not published.is_file() or explorer.read_bytes() != published.read_bytes():
            raise ValueError("Missing or outdated index.html")
        return {
            "groups": result["groups"],
            "runs": result["runs"],
            **counts,
            "explorer_sha256": sha(explorer),
        }
