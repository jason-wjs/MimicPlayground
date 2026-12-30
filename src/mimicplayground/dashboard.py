"""Build a network-free explorer from public aggregates, never from motion rows."""

import json
import math
import re
from pathlib import Path
from statistics import mean, median, stdev

from . import quality
from .catalog import for_scope
from .compare import RULES, read

# The public schema deliberately excludes filenames, commands, GPU IDs and per-clip evidence.
IDENT = ("run", "method", "seed", "recipe")
METRICS = [
    "seconds",
    "failed",
    "count",
    "steps",
    "progress",
    "mpjpe_mm",
    "p95_mpjpe_mm",
    "joint_deg",
    "p95_joint_deg",
    "root_xy_cm",
    "p95_root_xy_cm",
    "end_effector_mm",
    "p95_end_effector_mm",
    "delay20_failed",
    "delay20_steps",
    "delay20_progress",
    "delay20_mpjpe_mm",
    "dr_failed",
    "dr_steps",
    "dr_progress",
    "dr_drop_pp",
    "dr_mpjpe_mm",
    "saturation",
    "rate",
    "foot_slide_cm_s",
    "contact_clips",
    "last_logged_iteration",
    "logged_steps",
    "median_iters_s",
    "p99_ms",
    "latency_samples",
    "clips_loaded",
    "shards_loaded",
    "first_all_shards_update",
    "first_all_shards_save_s",
    "onnx_max_abs_error",
]
# Stable identities across the public overview and the standalone explorer (light, dark).
TRACKER_COLORS = {
    "xmimic": ("#007765", "#4fdfb6"),
    "mimicnow": ("#335fc0", "#94aeff"),
    "partymimic": ("#a02e69", "#ff92bf"),
    "nablamimic": ("#7046ae", "#c8aaff"),
    "flashmimic": ("#657218", "#c1d774"),
}
SPEED = ("time_to_coverage_s", "resolution_s", "time_to_quality_s")
SERIES = ("seconds", "failed", "mpjpe_mm")
PLACEHOLDER = '<script type="application/json" id="mplay-data">'
LINKS = (
    ("fixed_budget.csv", "Fixed budget CSV"),
    ("speedrun.csv", "Speedrun CSV"),
    ("pareto.json", "Frontier"),
    ("paired.json", "Paired tests"),
    ("dataset_manifest.json", "Manifest"),
)


def _numbers(data, keys):
    values = {k: data[k] for k in keys if k in data}
    if any(v is not None and (type(v) not in (int, float) or not math.isfinite(v)) for v in values.values()):
        raise ValueError("Expected finite public measurements")
    return values


def _point(row, spec, recipe):
    if (
        row.get("complete") is not True
        or row.get("full") is not True
        or row["count"] != spec.clips
        or row.get("scope", spec.scope) != spec.scope
        or row["recipe"] != recipe
        or type(row["seed"]) is not int
        or not 0 < row["seconds"] <= RULES["budget_s"]
        or any(
            type(row[k]) is not int or not 0 <= row[k] <= spec.clips
            for k in ("failed", "delay20_failed", "dr_failed")
        )
    ):
        raise ValueError("Only complete, comparable three-profile replays belong in a result group")
    for field in ("run", "method", "recipe"):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_+.-]{0,100}", row[field]):
            raise ValueError("Use a short public identifier")
    return {k: row[k] for k in IDENT} | _numbers(row, METRICS)


def _speed(row, last):
    levels = {}
    for level, observation in row["milestones"].items():
        status = observation["status"]
        times = _numbers(observation, ("seconds", "observed_s"))
        certified = times.get("seconds")
        seen = times.get("observed_s")
        if (
            level not in RULES["milestones"]
            or status not in ("certified", "unresolved", "not_reached")
            or (certified is not None) != (status == "certified")
            or certified is not None
            and seen != certified
            or seen is not None
            and (status == "not_reached" or not 0 < seen <= last["seconds"])
        ):
            raise ValueError("Invalid speedrun evidence")
        levels[level] = {"status": status, **times}
    if "100" not in levels or levels["100"].get("seconds") != row.get("time_to_coverage_s"):
        raise ValueError("Coverage time lacks the corresponding certificate")
    screen = [_numbers(p, SERIES) for p in row.get("screen", [])]
    previous = 0
    for p in screen:
        if not previous < p["seconds"] <= last["seconds"] or not 0 <= p["failed"] <= 4096:
            raise ValueError("Expected ordered screening checkpoints")
        previous = p["seconds"]
    return {"run": row["run"], **_numbers(row, SPEED), "milestones": levels, "screen": screen}


def _pair(data):
    result = {}
    for p in data.get("seeds", []):
        nominal = p["profiles"]["nominal"]
        shared = nominal.get("paired", {})
        result[str(p["seed"])] = {
            **_numbers(nominal, ("common_success", "recovered", "lost", "common_failed")),
            **{
                key: _numbers(shared.get(key, {}), ("mpjpe_mm", "root_xy_cm"))
                for key in ("baseline", "candidate")
            },
            **{
                k: [s for s in p.get(k, []) if re.fullmatch(r"[a-z0-9_.]+", s)]
                for k in ("improved", "regressions")
            },
        }
    return {"eligible": data.get("eligible"), "seeds": result}


def _verify_earlier(manifest, fixed, front):
    from .nominations import valid_digest

    # Older release manifests described only the final policy in each run.
    if "frontier_schema" not in manifest and not any(
        "earlier_frontier" in d for d in manifest["runs"].values()
    ):
        return
    if manifest.get("frontier_schema") != "earlier-saves-v1":
        raise ValueError("Unknown frontier provenance format")
    for name, final in fixed.items():
        points = sorted(
            (p for p in front if p["run"] == name and p["seconds"] < final["seconds"]),
            key=lambda p: p["seconds"],
        )
        records = manifest["runs"][name].get("earlier_frontier", [])
        if len(records) != len(points):
            raise ValueError("Missing earlier frontier provenance")
        previous = 0
        for r, p in zip(records, points, strict=True):
            keys = {"seconds", "checkpoint_sha256", "policy_sha256", "replay_s"}
            if "p99_ms" in p:
                keys.update(("p99_ms", "latency_samples"))
            if (
                set(r) != keys
                or not previous < r["seconds"] == p["seconds"]
                or any(not valid_digest(r[k]) for k in ("checkpoint_sha256", "policy_sha256"))
                or type(r["replay_s"]) not in (int, float)
                or not math.isfinite(r["replay_s"])
                or r["replay_s"] <= 0
                or any(r.get(k) != p.get(k) for k in ("p99_ms", "latency_samples"))
                or "p99_ms" in r
                and (
                    type(r["p99_ms"]) not in (int, float)
                    or not 0 < r["p99_ms"] < math.inf
                    or type(r["latency_samples"]) is not int
                    or r["latency_samples"] <= 0
                )
            ):
                raise ValueError("Inconsistent earlier frontier provenance")
            previous = r["seconds"]


def _verify_latency_pairs(manifest, fixed, front):
    """A release using a second core retains the first measurement across the whole cohort."""
    from .nominations import valid_digest

    runs = manifest["runs"]
    if not any("latency_pair" in row for row in runs.values()):
        return
    keys = {"schema", "trial", "p99_ms", "trace_sha256", "guard_sha256"}
    for name, final in fixed.items():
        proof = runs[name].get("latency_pair")
        if (
            not isinstance(proof, dict)
            or set(proof) != keys
            or proof["schema"] != "guarded-latency-pair-v1"
            or proof["trial"] != "first"
            or any(not isinstance(proof[k], list) or len(proof[k]) != 2 for k in keys - {"schema", "trial"})
            or any(type(x) not in (int, float) or not 0 < x < math.inf for x in proof["p99_ms"])
            or proof["p99_ms"][0] != final.get("p99_ms")
            or type(final.get("latency_samples")) is not int
            or final["latency_samples"] <= 0
            or any(
                not all(map(valid_digest, proof[k])) or proof[k][0] == proof[k][1]
                for k in ("trace_sha256", "guard_sha256")
            )
        ):
            raise ValueError("Invalid guarded latency pair in the release")
    for row in front:
        final = fixed[row["run"]]
        if row["seconds"] == final["seconds"] and any(
            row.get(k) != final[k] for k in ("p99_ms", "latency_samples")
        ):
            raise ValueError("Inconsistent final policy latency on the frontier")


def group(data, manifest=None, pairs=None):
    """Separate protocol, recipe and calibration from comparison runs."""
    spec = for_scope(data["scope"])
    recipe = data["fixed_budget"][0]["recipe"]
    fixed = [_point(row, spec, recipe) for row in data["fixed_budget"]]
    by_run = {r["run"]: r for r in fixed}
    if len(by_run) != len(fixed) or len({(r["method"], r["seed"]) for r in fixed}) != len(fixed):
        raise ValueError("Duplicate run, method or seed")
    seeds = {r["seed"] for r in fixed}
    if RULES["calibration_seed"] in seeds and len(seeds) > 1:
        raise ValueError("Calibration requires a separate result group")
    cohort = (
        "calibration"
        if RULES["calibration_seed"] in seeds
        else ("comparison" if seeds <= set(RULES["formal_seeds"]) else "additional")
    )
    front = [_point(r, spec, recipe) for r in data["pareto"]]
    for row in front:
        last = by_run.get(row["run"])
        if (
            not last
            or row["failed"]
            or row["seconds"] > last["seconds"]
            or any(row[k] != last[k] for k in IDENT)
        ):
            raise ValueError("Pareto entry lacks full nominal coverage or a matching run")
    if len(data["speedrun"]) != len(fixed) or {r["run"] for r in data["speedrun"]} != set(by_run):
        raise ValueError("Missing or duplicate speedrun evidence")
    speeds = []
    gates = data.get("gates")
    if manifest and (manifest.get("quality_gates") or {}) != (gates or {}):
        raise ValueError("Manifest and report quality gates differ")
    for r in data["speedrun"]:
        last = by_run[r["run"]]
        speed = _speed(r, last)
        if proof := quality.verify(r, gates, last, front, spec):
            speed["quality"] = proof
        speeds.append(speed)
    methods = {r["method"] for r in fixed}
    baseline = (manifest or {}).get("baseline")
    if manifest and (
        manifest["protocol"] != spec.protocol
        or manifest["recipe"] != recipe
        or manifest["clips"] != spec.clips
        or set(manifest["runs"]) != set(by_run)
    ):
        raise ValueError("Manifest does not match public aggregates")
    if manifest:
        from . import after_coverage

        after_coverage.verify(manifest, by_run, {r["run"]: r for r in speeds})
        _verify_earlier(manifest, by_run, front)
        _verify_latency_pairs(manifest, by_run, front)
    return {
        "scope": spec.scope,
        "protocol": spec.protocol,
        "title": spec.title,
        "clips": spec.clips,
        "frames": spec.frames,
        "recipe": recipe,
        "cohort": cohort,
        "fixed": fixed,
        "speed": speeds,
        "pareto": front,
        "baseline": baseline if baseline in methods else None,
        "comparisons": {k: _pair(v) for k, v in (pairs or {}).items() if k in methods},
        "gates": _numbers(data.get("gates") or {}, METRICS),
    }


def load_group(path, *, ranked=None):
    """Read either the JSON output of mplay report or an already generated standalone report."""
    if path.is_dir():
        source = (path / "report.html").read_text()
        _, marker, tail = source.partition(PLACEHOLDER)
        if not marker:
            raise ValueError("This older report requires the original aggregate JSON with screen curves")
        doc = json.loads(tail.split("</script>", 1)[0])
        if doc["version"] != 1 or len(doc["groups"]) != 1:
            raise ValueError("Expected a single versioned release")
        panel = doc["groups"][0]
        data = {"scope": panel["scope"], "speedrun": panel["speed"], "gates": panel["gates"]}
        for key, name in (("fixed_budget", "fixed"), ("pareto", "pareto")):
            data[key] = [r | {"full": True, "complete": True} for r in panel[name]]
        folder = path
    else:
        data, folder = read(path), path.with_suffix("")
    manifest = folder / "dataset_manifest.json"
    pairs = folder / "paired.json"
    source = read(manifest) if manifest.is_file() else None
    comparisons = read(pairs) if pairs.is_file() else {}
    panel = group(data, source, comparisons)
    conditions = folder / "conditions.json"
    if source and "first_passes" in source and not conditions.is_file():
        raise ValueError("Missing paired evidence for the first-pass comparison")
    if conditions.is_file():
        from . import pair_decisions
        from .conditions import checked

        panel["conditions"] = checked(
            read(conditions), source, {r["run"]: r for r in panel["fixed"]}, frontier=panel["pareto"]
        )
        pair_decisions.attach(panel, comparisons)
    local = {
        (panel["scope"], point["method"], point["recipe"], point["seed"]): (source, point)
        for point in panel["fixed"]
        if source
    }
    diagnostic = folder.with_name(folder.name + "-pose-tail.json")
    sensitivity = folder.with_name(folder.name + "-pose-target.json")
    if diagnostic.is_file() or sensitivity.is_file():
        from . import pose_tail_view

        try:
            tail = read(diagnostic)
            panel["pose_tail"] = pose_tail_view.checked(tail, panel, local, comparisons)
            if sensitivity.is_file():
                from . import pose_target_view

                panel["pose_target"] = pose_target_view.checked(read(sensitivity), tail)
        except (AttributeError, FileNotFoundError, KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid pose tail data in {diagnostic}") from exc
    if ranked is not None:
        ranked.update(local)
    return panel


def scaling_series(path, *, sources=None, recipes=None):
    """Use the same six-policy intersection for each training-set comparison."""
    from . import scaling_view

    return scaling_view.series(path, sources=sources, recipes=recipes)


def _held_row(seeds, reported, n):
    """Rebuild the plotted observations from one tracker's three seed rows."""
    numbers = []
    for r in seeds:
        failed, shared = r["heldout_failed"], r["shared_clips"]
        values = _numbers(
            r, ("seed", "checkpoint_s", "shared_mpjpe_mm", "shared_root_xy_cm", "shared_joint_mae_deg")
        )
        if (
            r["heldout_clips"] != n
            or type(failed) is not int
            or not 0 <= failed <= n
            or type(shared) is not int
            or not 0 <= shared <= n - failed
            or r["heldout_success"] != 1 - failed / n
            or not 0 < values["checkpoint_s"] <= RULES["budget_s"]
            or any(
                (values[k] is None) != (shared == 0) or values[k] is not None and values[k] < 0
                for k in ("shared_mpjpe_mm", "shared_root_xy_cm", "shared_joint_mae_deg")
            )
        ):
            raise ValueError("Invalid per-seed transfer observation")
        numbers.append({**values, "failed": failed})
    shared = reported["shared_clips"]
    errors = [p["shared_mpjpe_mm"] for p in numbers]
    f = sum(p["failed"] for p in numbers)
    expected = {
        "heldout_rollouts": n * len(seeds),
        "heldout_failed": f,
        "heldout_success": 1 - f / (n * len(seeds)),
        "median_checkpoint_s": median(p["checkpoint_s"] for p in numbers),
        "mean_shared_mpjpe_mm": mean(errors) if shared else None,
        "sd_shared_mpjpe_mm": stdev(errors) if shared else None,
    }
    if reported["seeds"] != RULES["formal_seeds"] or any(reported[k] != v for k, v in expected.items()):
        raise ValueError("Inconsistent three-seed transfer aggregate")
    return {"method": reported["method"], "seeds": numbers, "sd": expected["sd_shared_mpjpe_mm"]}


def cohort_series(paths, *, nabla_recipes=None):
    """Use a single intersection across methods as well as seeds for each condition."""
    from . import full_heldout as held
    from .catalog import BONES
    from .sim import PROFILES

    panels = {}
    four_method_rows = {}
    seeds = RULES["formal_seeds"]
    reference = ["xmimic", "mimicnow", "partymimic"]
    for path in paths:
        d = read(path)
        spec, recipe = for_scope(d["training_set"]), d["recipe"]
        methods = d["methods"]
        key = spec.scope, recipe, len(methods)
        if (
            key in panels
            or recipe not in ("official", "budget30")
            or d["schema"] != "scaling-g1-cohort-v1"
            or d["diagnostic_only"] is not True
            or d["scope"] != "unseen_sources"
            or d["protocol"] != held.PROTOCOL
            or d["split"] != "all296"
            or d["selection_sha256"] != held.SELECTION_SHA
            or d.get("xml_sha256") != held.XML_SHA
            or methods != reference
            and (spec is not BONES or methods != [*reference, "nablamimic"])
            or d["seeds"] != seeds
            or d["profiles"] != list(PROFILES)
        ):
            raise ValueError("Expected one held-out cohort per training set, recipe and method group")
        rows = {(r["profile"], r["method"], r["seed"]): r for r in d["rows"]}
        summaries = {(r["profile"], r["method"]): r for r in d["matched"]}
        if (
            len(rows) != len(d["rows"])
            or len(summaries) != len(d["matched"])
            or summaries.keys() != {(p, m) for p in PROFILES for m in methods}
            or rows.keys() != {(p, m, s) for p, m in summaries for s in seeds}
            or any(type(r["seed"]) is not int for r in d["rows"])
            or any((r["training_set"], r["recipe"]) != key[:2] for r in (*d["rows"], *d["matched"]))
            or any(
                len({(rows[p, m, s]["checkpoint_s"], rows[p, m, s].get("updates")) for p in PROFILES}) != 1
                for m in methods
                for s in seeds
            )
        ):
            raise ValueError("Missing or inconsistent held-out policies")
        profiles = []
        for profile in PROFILES:
            records = [rows[profile, m, s] for m in methods for s in seeds]
            shared = records[0]["shared_clips"]
            matched = [summaries[profile, m] for m in methods]
            if any(r["shared_clips"] != shared for r in (*records, *matched)) or shared < held.CLIPS - sum(
                r["heldout_failed"] for r in records
            ):
                raise ValueError("Inconsistent intersection across policies")
            observed = [
                _held_row([rows[profile, m, s] for s in seeds], summaries[profile, m], held.CLIPS)
                for m in methods
            ]
            profiles.append({"profile": profile, "shared": shared, "rows": observed})
        panels[key] = {
            "scope": spec.scope,
            "title": spec.title,
            "recipe": recipe,
            "clips": held.CLIPS,
            "policies": len(methods) * len(seeds),
            "profiles": profiles,
        }
        if len(methods) == 4:
            four_method_rows[recipe] = rows
    if nabla_recipes:
        from . import scaling_view

        views = scaling_view.nabla_recipes(nabla_recipes, four_method_rows)
        for recipe in four_method_rows:
            for panel in panels[BONES.scope, recipe, 4]["profiles"]:
                panel["nabla_recipes"] = views[panel["profile"]]
    return [panels[k] for k in sorted(panels, key=lambda k: (k[0], k[1] != "official", k[2]))]


def _sampled_device(row):
    if "gpu_samples" not in row:
        return {}
    fields = ("period_s", "samples", "observed_s", "peak_sampled_mib", "utilization_pct", "power_w")
    sample = _numbers(row["gpu_samples"], fields)
    if (
        any(sample.get(k) is None for k in fields)
        or any(type(sample[k]) is not int for k in ("period_s", "samples", "peak_sampled_mib"))
        or sample["period_s"] <= 0
        or sample["samples"] <= 0
        or not 0 < sample["observed_s"] <= row["checkpoint_s"] + 1e-6
        or sample["observed_s"] > sample["samples"] * (sample["period_s"] + 1)
        or not 0 <= sample["utilization_pct"] <= 100
        or min(sample["power_w"], sample["peak_sampled_mib"]) < 0
    ):
        raise ValueError("Invalid sampled device measurements")
    return {"gpu_samples": sample}


def _nominal_evidence(row, spec):
    """Recompute each time bound from the public save history, independently of ranked results."""
    from .boards import trace_levels
    from .coverage_view import costs

    if "nominal_trace" not in row:
        if "subset_costs" in row:
            raise ValueError("Subset costs require checkpoint evidence")
        return {}
    trace = []
    previous = 0
    for save in row["nominal_trace"]:
        time, failed, full = save.get("seconds"), save.get("failure_floor"), save.get("full_nominal")
        if (
            type(time) not in (int, float)
            or not previous < time <= row["checkpoint_s"]
            or type(failed) is not int
            or not 0 <= failed <= spec.clips
            or type(full) is not bool
        ):
            raise ValueError("Invalid nominal evidence or save order")
        trace.append({"seconds": time, "failure_floor": failed, "full_nominal": full})
        previous = time
    if (
        len(trace) != row["saved"]
        or previous != row["checkpoint_s"]
        or trace[-1]["failure_floor"] < row["profiles"]["nominal"]["failed"]
    ):
        raise ValueError("Nominal evidence does not match the development run")
    levels = trace_levels(trace, spec.scope)
    result = {"nominal_trace": trace, "coverage": levels}
    if "subset_costs" in row:
        result["subset_costs"] = costs(row["subset_costs"], trace, levels, spec)
    return result


def _matched_full(ranked, data, row, latency_trials=None, *, frontier=None):
    """Link independent measurements only for the very same save and evaluator."""
    key = data["scope"], row["method"], row["recipe"], row["seed"]
    if not ranked or key not in ranked:
        return {}
    manifest, point = ranked[key]
    source = manifest["runs"][point["run"]]
    earlier = row["checkpoint_s"] != point["seconds"]
    if earlier and frontier is not None:
        entry = frontier.get((*key, row["checkpoint_s"]))
        proof = next(
            (p for p in source.get("earlier_frontier", []) if p["seconds"] == row["checkpoint_s"]), None
        )
        if not entry or not proof:
            return {}
        source = source | proof
        point = entry
    versions = ("protocol", "fixture_sha256", "xml_sha256", "mujoco", "ort")
    hashes = ("upstream", "adapter_sha256", "checkpoint_sha256", "policy_sha256")
    if (
        manifest.get("init") != "p_init"
        or point["seconds"] != row["checkpoint_s"]
        or any(not data.get(k) or data[k] != manifest.get(k) for k in versions)
        or any(not row.get(k) or row[k] != source.get(k) for k in hashes)
    ):
        return {}
    if (
        latency_trials
        and "latency_pair" in source
        and (
            [trial["p99_ms"] for trial in latency_trials] != source["latency_pair"]["p99_ms"]
            or latency_trials[0]["samples"] != point["latency_samples"]
        )
    ):
        raise ValueError("Public latency study differs from the paired release")
    full = {"count": point["count"]}
    if frontier is not None:
        full["earlier"] = earlier
    for profile, prefix in (("nominal", ""), ("delay20", "delay20_"), ("dr", "dr_")):
        failed = point[prefix + "failed"]
        dev = row["profiles"][profile]["failed"]
        if not 0 <= failed - dev <= point["count"] - data["clips"]:
            raise ValueError("Development and full replay failure counts contradict each other")
        full[profile] = {"failed": failed, "mpjpe_mm": point.get(prefix + "mpjpe_mm")}
    trace = row.get("nominal_trace")
    if trace and trace[-1]["full_nominal"] and trace[-1]["failure_floor"] != point["failed"]:
        raise ValueError("Development and full replay nominal traces contradict each other")
    return {"matched_full": full}


def _history_matcher(ranked, groups):
    """Resolve the policy at each exact save time, including earlier frontier entries."""
    frontier = {
        (g["scope"], p["method"], p["recipe"], p["seed"], p["seconds"]): p
        for g in groups
        for p in g["pareto"]
    }

    def match(data, seed, point):
        implementation = data["implementation"]
        row = dict(
            point,
            method=data["method"],
            recipe=data["recipe"],
            seed=seed,
            upstream=implementation["commit"],
            adapter_sha256=implementation["adapter_sha256"],
        )
        return _matched_full(ranked, data, row, frontier=frontier)

    return match


def dev_groups(
    paths,
    latency_studies=(),
    *,
    ranked=None,
    start_studies=(),
    failure_timing=(),
    subset_checks=(),
    nominal_progress=(),
):
    """Subset observations stay outside all leaderboard filters and frontier calculations."""
    from . import failure_timing as horizons
    from . import latency_view, progress_view, start_view, subset_view
    from .conditions import checked_dev
    from .coverage_view import sampling
    from .diagnostics import MEASURES
    from .evaluate import SIZES
    from .sim import PROFILES

    datasets, sources = {}, {}
    trials = latency_view.index(latency_studies)
    for path in paths:
        data = read(path)
        spec = for_scope(data["scope"])
        n = SIZES["dev"]
        if (
            data.get("diagnostic_only") is not True
            or data["schema"] != "g1-dev-v1"
            or data["split"] != "dev"
            or data["protocol"] != spec.protocol
            or data["clips"] != n
            or not data["runs"]
            or spec.scope in datasets
        ):
            raise ValueError("Provide one dev diagnostic per dataset")
        rows, seen = [], set()
        for row in data["runs"]:
            key = row["method"], row["recipe"], row["seed"]
            if (
                not re.fullmatch("[a-z][a-z0-9_-]{0,47}", row["method"])
                or row["recipe"] not in ("budget30", "official")
                or type(row["seed"]) is not int
                or row["seed"] < 0
                or key in seen
                or not 0 < row["checkpoint_s"] <= RULES["budget_s"]
                or type(row["saved"]) is not int
                or row["saved"] < 1
                or set(row["profiles"]) != set(PROFILES)
            ):
                raise ValueError("Invalid or duplicate dev run")
            seen.add(key)
            profiles = {}
            for p, obs in row["profiles"].items():
                fields = _numbers(obs, MEASURES)
                if (
                    set(fields) != set(MEASURES)
                    or type(fields["failed"]) is not int
                    or not 0 <= fields["failed"] <= n
                    or type(fields["steps"]) is not int
                    or fields["steps"] < n
                    or not 0 < fields["progress"] <= 1
                    or not 0 <= fields["saturation"] <= 1
                    or any(v is not None and v < 0 for v in fields.values())
                ):
                    raise ValueError("Invalid dev profile")
                profiles[p] = fields
            shifts = {}
            if "relative_to_nominal" in row:
                shifts["relative_to_nominal"] = checked_dev(row["relative_to_nominal"], profiles, n)
            timing = latency_view.take(trials, data, row)
            rows.append(
                {
                    "method": key[0],
                    "recipe": key[1],
                    "seed": key[2],
                    "profiles": profiles,
                    **shifts,
                    **timing,
                    **_sampled_device(row),
                    **_nominal_evidence(row, spec),
                    **_matched_full(ranked, data, row, **timing),
                    **_numbers(
                        row,
                        (
                            "checkpoint_s",
                            "saved",
                            "last_logged_iteration",
                            "clips_loaded",
                            "shards_loaded",
                            "first_all_shards_update",
                            "first_all_shards_save_s",
                        ),
                    ),
                }
            )
        for observation in rows:
            observation.update(sampling(observation, spec))
        datasets[spec.scope] = {"title": spec.title, "scope": spec.scope, "clips": n, "runs": rows}
        sources[spec.scope] = data
    if trials:
        raise ValueError("A timing study references an unknown development policy")
    subset_view.attach(subset_checks, datasets, sources)
    progress_view.attach(nominal_progress, datasets, sources, ranked)
    horizons.attach(failure_timing, datasets, sources, ranked)
    start_view.attach(start_studies, datasets, sources)
    return list(datasets.values())


def render(
    groups,
    *,
    release=False,
    scaling=None,
    dev=None,
    cpu_profiles=None,
    reservation=None,
    cohorts=None,
    studies=None,
    paired=None,
    curves=None,
    fast_study=None,
    long_study=None,
):
    """The only dynamic HTML is safe JSON plus a fixed set of relative download links."""
    from .boards import FRONTIER_METRICS

    if not groups:
        raise ValueError("At least one result group is required")
    payload = {"version": 1, "groups": groups, "scaling": scaling or [], "frontier_metrics": FRONTIER_METRICS}
    if dev:
        payload["dev"] = dev
    if cpu_profiles:
        payload["cpu_profiles"] = cpu_profiles
    if reservation:
        payload["reservation"] = reservation
    if cohorts:
        payload["cohorts"] = cohorts
    if studies:
        payload["studies"] = studies
    if curves:
        payload["curves"] = curves
    if paired:
        payload["paired"] = paired
    if fast_study:
        payload["fast_study"] = fast_study
    if long_study:
        payload["long_study"] = long_study
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    for s in ("<", ">", "&"):
        data = data.replace(s, f"\\u{ord(s):04x}")
    template = Path(__file__).with_name("dashboard.html").read_text()
    links = "".join(f'<a href="{path}">{text}</a>' for path, text in LINKS) if release else ""
    template = template.replace("@@COLORS@@", json.dumps(TRACKER_COLORS))
    return template.replace("@@DOWNLOADS@@", links).replace("@@DATA@@", data)


def release_inputs(root):
    """Resolve only published aggregates in a benchmarks tree, in a stable order."""
    folders = sorted(root.glob("*_g1_v1"), key=lambda p: (p.name != "official_g1_v1", p.name))
    reports = [
        directory / name
        for directory in folders
        for name in ("comparison.json", "calibration.json")
        if (directory / name).is_file()
    ]
    if not reports:
        raise ValueError("Expected a released G1 report in the benchmarks tree")
    scaling = root / "scaling_g1_v1/summary.json"
    scaling_sources = scaling.parent / "sources.json"
    scaling_recipes = scaling.parent / "recipes.json"
    nabla_recipes = scaling.parent / "nabla_recipes.json"
    fast_study = scaling.parent / "nabla_fast.json"
    long_study = scaling.parent / "long3600.json"
    long_curve = scaling.parent / "long_curve.json"
    long_clock = scaling.parent / "mimicnow_clock.json"
    paired = root / "paired304k_v1"
    audit = paired / "data.json"
    reservation = root / "compute_v1/reservation.json"
    return {
        "paths": reports,
        "scaling": scaling if scaling.is_file() else None,
        "scaling_sources": scaling_sources if scaling_sources.is_file() else None,
        "scaling_recipes": scaling_recipes if scaling_recipes.is_file() else None,
        "nabla_recipes": nabla_recipes if nabla_recipes.is_file() else None,
        "fast_study": fast_study if fast_study.is_file() else None,
        "long_study": long_study if long_study.is_file() else None,
        "long_curve": long_curve if long_curve.is_file() else None,
        "long_clock": long_clock if long_clock.is_file() else None,
        "cohorts": sorted((scaling.parent / "cohorts").glob("*.json")),
        "diagnostics": sorted((root / "g1_dev_v1").glob("*.json")),
        "cpu_profiles": sorted((root / "cpu_replay_v1/components").glob("*.json")),
        "subset_checks": sorted((root / "cpu_replay_v1/subsets").glob("*.json")),
        "reservation": reservation if reservation.is_file() else None,
        "latency_studies": sorted((root / "cpu_replay_v1").glob("latency-*.json")),
        "recipe_pairs": sorted((root / "g1_recipe_pairs_v1").glob("*.json")),
        "recipe_consistency": sorted((root / "g1_recipe_pairs_v1/consistency").glob("*.json")),
        "recipe_draws": sorted((root / "g1_recipe_pairs_v1/draws").glob("*.json")),
        "library_pairs": sorted((root / "g1_library_pairs_v1").glob("*.json")),
        "library_consistency": sorted((root / "g1_library_pairs_v1/consistency").glob("*.json")),
        "start_studies": sorted((root / "g1_starts_v1").glob("*.json"))
        + sorted((root / "g1_starts_v1/population").glob("*.json")),
        "failure_timing": sorted((root / "g1_failure_timing_v1").glob("*.json")),
        "nabla_access": sorted((root / "g1_nabla_access_v1").glob("*.json")),
        "studies": sorted((root / "g1_studies_v1").glob("*.json")),
        "curves": sorted((root / "g1_curves_v1").glob("*.json")),
        "nominal_progress": sorted((root / "g1_curves_v1/nominal").glob("*.json"))
        + sorted((root / "g1_curves_v1/checks").glob("*-late-failures.json"))
        + sorted((root / "g1_curves_v1/checks").glob("*-shared-gains.json")),
        "nabla_traces": sorted((root / "g1_curves_v1/traces").glob("*.json")),
        "research": sorted((root / "g1_research_v1").glob("*.json")),
        "research_repeats": sorted((root / "g1_research_v1/repeats").glob("*.json")),
        "paired": sorted(paired.glob("*.json"), key=lambda p: (p != audit, p.name)),
    }


def build(
    paths,
    out,
    *,
    scaling=None,
    scaling_sources=None,
    scaling_recipes=None,
    nabla_recipes=None,
    nabla_access=None,
    diagnostics=None,
    cpu_profiles=None,
    reservation=None,
    cohorts=None,
    studies=None,
    research=None,
    research_repeats=None,
    paired=None,
    latency_studies=None,
    recipe_pairs=None,
    recipe_consistency=None,
    recipe_draws=None,
    library_pairs=None,
    library_consistency=None,
    start_studies=None,
    failure_timing=None,
    subset_checks=None,
    nominal_progress=None,
    curves=None,
    nabla_traces=None,
    fast_study=None,
    long_study=None,
    long_curve=None,
    long_clock=None,
):
    from . import (
        cpu_view,
        curve_view,
        fast_view,
        long_view,
        paired_view,
        recipe_draw_view,
        research_view,
        reservation_view,
        study_view,
    )
    from . import library_consistency as library_study
    from . import library_pairs as library_view
    from . import nabla_access as shard_view
    from . import recipe_consistency as consistent
    from . import recipe_pairs as pair_view

    if (scaling_sources or scaling_recipes) and not scaling:
        raise ValueError("Source and recipe analyses require a matching --scaling summary")
    if (long_curve or long_clock) and not long_study:
        raise ValueError("Pass --long-study with the history or timing of one-hour policy pairs")
    ranked = {}
    groups = [load_group(path, ranked=ranked) for path in paths]
    labels = {(g["scope"], g["recipe"], g["cohort"]) for g in groups}
    if len(groups) != len(labels):
        raise ValueError("Build a single report for each dataset, recipe and cohort")
    pair_view.attach(recipe_pairs or [], ranked)
    consistent.attach(recipe_consistency or [], ranked, groups)
    recipe_draw_view.attach(recipe_draws or [], ranked)
    library_view.attach(library_pairs or [], ranked)
    library_study.attach(library_consistency or [], ranked, groups)
    shard_view.attach(nabla_access or [], ranked, groups)
    doc = render(
        groups,
        scaling=scaling_series(scaling, sources=scaling_sources, recipes=scaling_recipes)
        if scaling
        else None,
        dev=dev_groups(
            diagnostics or [],
            latency_studies or [],
            ranked=ranked,
            start_studies=start_studies or [],
            failure_timing=failure_timing or [],
            subset_checks=subset_checks or [],
            nominal_progress=nominal_progress or [],
        ),
        cpu_profiles=cpu_view.series(cpu_profiles or [], diagnostics or []),
        reservation=reservation_view.checked(read(reservation)) if reservation else None,
        cohorts=cohort_series(cohorts or [], nabla_recipes=nabla_recipes),
        studies=study_view.series(studies or [])
        + research_view.series(research or [], research_repeats or []),
        curves=curve_view.series(
            curves or [], diagnostics or [], traces=nabla_traces or [], match=_history_matcher(ranked, groups)
        ),
        paired=paired_view.series(paired or []),
        fast_study=fast_view.checked(read(fast_study)) if fast_study else None,
        long_study=long_view.checked(
            read(long_study),
            read(long_curve) if long_curve else None,
            read(long_clock) if long_clock else None,
        )
        if long_study
        else None,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as f:
        f.write(doc)
    return {"groups": len(groups), "runs": sum(len(g["fixed"]) for g in groups), "path": str(out)}
