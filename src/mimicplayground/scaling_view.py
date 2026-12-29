"""Validate source-weighted transfer and recipe changes against the held-out G1 reports."""

import math
import re
from statistics import mean, median, stdev

from . import full_heldout as held
from .catalog import BONES, FULL
from .compare import RULES, read
from .sim import PROFILES
from .transfer_view import count

SEEDS = RULES["formal_seeds"]
# The fixed 296-clip selection has disjoint source paths in these two subsets.
SELECTION = {"all": (held.CLIPS, 149), "motion_decode": (247, 100), "100style": (49, 49)}
RECIPES = ("official", "budget30")


def _valid_seeds(values):
    return values == SEEDS and all(type(x) is int for x in values)


def _report(path, schema):
    data = read(path)
    if (
        data["schema"] != schema
        or data["diagnostic_only"] is not True
        or data["split"] != "all296"
        or data["protocol"] != held.PROTOCOL
        or data["selection_sha256"] != held.SELECTION_SHA
        or data["xml_sha256"] != held.XML_SHA
    ):
        raise ValueError("Expected an independent 296-motion transfer report")
    return data


def _index(rows, fields, expected):
    index = {tuple(r[k] for k in fields): r for r in rows}
    if (
        len(index) != len(rows)
        or index.keys() != expected
        or ("seed" in fields and any(type(r["seed"]) is not int for r in rows))
    ):
        raise ValueError("Missing, duplicate or unexpected scaling observations")
    return index


def _number(x):
    if type(x) not in (float, int) or not math.isfinite(x):
        raise ValueError("Expected a finite held-out effect")
    return x


def _matches(observed, expected):
    if expected is None:
        return observed is None
    return math.isclose(_number(observed), expected, abs_tol=1e-10, rel_tol=1e-11)


def measures(row):
    """Only project scores on supported subsets of the pinned selection."""
    n = count(row["clips"])
    output = {}
    for k, total in (("qpos_groups", 290), ("source_groups", SELECTION["all"][1])):
        size = count(row.get(k, 0), min(n, total))
        if bool(n) != bool(size) or total - size > held.CLIPS - n:
            raise ValueError("Impossible common support for transfer scores")
        output[k] = size
    for part in ("motion_decode", "100style"):
        k = part + "_clips"
        output[k] = count(row.get(k, 0), SELECTION[part][0])
    if output["motion_decode_clips"] + output["100style_clips"] != n:
        raise ValueError("Subsets do not cover the same shared motions")
    for k in (
        "mpjpe_mm",
        "root_xy_cm",
        "joint_mae_deg",
        "source_mpjpe_mm",
        "qpos_mpjpe_mm",
        "motion_decode_mpjpe_mm",
        "100style_mpjpe_mm",
    ):
        support = output.get(k.removesuffix("_mpjpe_mm") + "_clips", n)
        value = row.get("mean_" + k)
        if (value is None) != (support == 0) or support and _number(value) < 0:
            raise ValueError("Missing or invalid shared error")
        output["mean_" + k] = value
        if k in ("mpjpe_mm", "root_xy_cm"):
            sd = row.get("sd_" + k)
            if (sd is None) != (not n) or n and not 0 <= _number(sd) <= value * math.sqrt(len(SEEDS)) + 1e-10:
                raise ValueError("Invalid dispersion of the three non-negative errors")
            output["sd_" + k] = sd
    if n:
        weighted = sum(
            output[part + "_clips"] * (output["mean_" + part + "_mpjpe_mm"] or 0)
            for part in ("motion_decode", "100style")
        )
        if not _matches(output["mean_mpjpe_mm"], weighted / n):
            raise ValueError("Overall error differs from the subset scores")
    return output


def _trial(row, failed, shared):
    step = row["updates"]
    if (
        row["heldout_clips"] != held.CLIPS
        or count(row["heldout_failed"]) != failed
        or row["heldout_success"] != 1 - failed / held.CLIPS
        or count(row["paired_clips"]) != shared
        or not 0 < _number(row["checkpoint_s"]) <= RULES["budget_s"]
        or step is not None
        and (type(step) is not int or step <= 0)
    ):
        raise ValueError("Inconsistent per-seed scaling evidence")
    if not shared:
        if row["paired_mpjpe_mm"] is not None:
            raise ValueError("No pose score exists without shared completions")
        return None
    score = _number(row["paired_mpjpe_mm"])
    if score < 0 or shared == held.CLIPS and not _matches(score, row["heldout_mpjpe_mm"]):
        raise ValueError("Invalid per-seed pose measurement")
    return score


def _training_pair(pair, bones, full):
    common, both, recovered, lost = (
        count(pair[k]) for k in ("common_success", "common_failed", "recovered", "lost")
    )
    if common + both + recovered + lost != held.CLIPS:
        raise ValueError("Incomplete paired scaling outcomes")
    a = _trial(bones, both + recovered, common)
    b = _trial(full, both + lost, common)
    if not _matches(pair["full_minus_bones_mpjpe_mm"], b - a if common else None):
        raise ValueError("Different per-seed scaling effect")
    return common


def panel(data, tag, sides):
    """Verify the two groups of three controllers before presenting a six-way intersection."""
    scopes = (BONES.scope, FULL.scope)
    if set(sides) != set(scopes):
        raise ValueError("Missing scaling counterpart")
    n = count(sides[BONES.scope]["clips"])
    if n != count(sides[FULL.scope]["clips"]):
        raise ValueError("Inconsistent six-policy intersection")

    def group(name):
        return (r for r in data[name] if r["seed"] in SEEDS and all(r[k] == v for k, v in tag.items()))

    trials = _index(
        list(group("rows")), ("seed", "training_set"), {(s, lib) for s in SEEDS for lib in scopes}
    )
    pairs = _index(list(group("pairs")), ("seed",), {(s,) for s in SEEDS})
    shared = [_training_pair(pairs[s,], trials[s, BONES.scope], trials[s, FULL.scope]) for s in SEEDS]
    if not sum(shared) - 2 * held.CLIPS <= n <= min(shared):
        raise ValueError("Intersection contradicts the per-seed coverage")

    result = tag | {"clips": n}
    for scope, row in sides.items():
        rows = [trials[s, scope] for s in SEEDS]
        scores = measures(row)
        # If the per-seed pairs all have the same support as the six-way intersection,
        # the three pairs must contain precisely the same motions.
        if n and all(size == n for size in shared):
            for metric in ("mpjpe_mm", "root_xy_cm", "joint_mae_deg", "source_mpjpe_mm", "qpos_mpjpe_mm"):
                values = [_number(t["paired_" + metric]) for t in rows]
                if not _matches(scores["mean_" + metric], mean(values)) or (
                    "sd_" + metric in scores and not _matches(scores["sd_" + metric], stdev(values))
                ):
                    raise ValueError("Inconsistent means on equal sets of shared motions")
        result[scope] = scores | {
            "failed": sum(p["heldout_failed"] for p in rows),
            "seconds": median(p["checkpoint_s"] for p in rows),
            "updates": median(p["updates"] for p in rows) if all(p["updates"] for p in rows) else None,
        }
    for k in ("motion_decode_clips", "100style_clips", "source_groups", "qpos_groups"):
        if result[scopes[0]][k] != result[scopes[1]][k]:
            raise ValueError("The two training sets must use identical shared motions")
    return result


def series(path, *, sources=None, recipes=None):
    data = _report(path, "scaling-g1-v1")
    groups = {}
    fields = ("method", "recipe", "profile")
    for row in data["matched"]:
        tag = tuple(row[k] for k in fields)
        group = groups.setdefault(tag, {})
        scope = row["training_set"]
        if (
            not _valid_seeds(row["seeds"])
            or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,64}", row["method"])
            or row["profile"] not in PROFILES
            or row["recipe"] not in RECIPES
            or scope in group
        ):
            raise ValueError(
                "Expected unique training sets with three formal seeds and a known recipe and profile"
            )
        group[scope] = row
    result = {tag: panel(data, dict(zip(fields, tag, strict=True)), sides) for tag, sides in groups.items()}
    if sources:
        _sources(result, sources)
    if recipes:
        _recipes(result, data, recipes)
    return sorted(
        result.values(), key=lambda p: (p["method"], p["recipe"] != "official", PROFILES.index(p["profile"]))
    )


def source_effect(data, n):
    """Project only the observed effect and source counts. No score exists on an empty set."""
    if not n and data is None:
        return None
    if not n or not isinstance(data, dict):
        raise ValueError("Inconsistent source coverage")
    changes = [_number(v) for v in data["seed_deltas"]]
    delta = _number(data["mean_delta"])
    bounds = data["leave_one_out"]
    result = {
        key: count(data[key], n)
        for key in ("improved", "unchanged", "worsened", "improved_all_seeds", "worsened_all_seeds")
    }
    if (
        len(changes) != len(SEEDS)
        or not _matches(delta, mean(changes))
        or result["improved"] + result["unchanged"] + result["worsened"] != n
        or any(result[k + "_all_seeds"] > result[k] for k in ("improved", "worsened"))
        or n == 1
        and bounds is not None
        or n > 1
        and (
            not isinstance(bounds, list)
            or len(bounds) != 2
            or not _number(bounds[0]) - 1e-10 <= delta <= _number(bounds[1]) + 1e-10
        )
    ):
        raise ValueError("Invalid source effects or direction counts")
    return result | {
        "mean_delta": delta,
        "median_delta": _number(data["median_delta"]),
        "seed_deltas": changes,
        "leave_one_out": bounds,
    }


def _subset(row, key):
    clips, total = SELECTION[key]
    shared = count(row["shared_clips"], clips)
    sources = count(row["shared_sources"], min(total, shared))
    failed = [count(row[k], 3 * clips) for k in ("bones_failed", "full_failed")]
    if (
        row["total_clips"] != clips
        or row["total_sources"] != total
        or total - sources > clips - shared
        or bool(shared) != bool(sources)
        or not clips - shared <= sum(failed)
        or max(failed) > 3 * (clips - shared)
    ):
        raise ValueError("Inconsistent transfer subset counts")
    return {
        "shared_clips": shared,
        "total_clips": clips,
        "shared_sources": sources,
        "total_sources": total,
        "bones_failed": failed[0],
        "full_failed": failed[1],
        "mpjpe_mm": source_effect(row["mpjpe_mm"], sources),
        "root_xy_cm": source_effect(row["root_xy_cm"], sources),
    }


def _sources(series, path):
    report = _report(path, "scaling-g1-sources-v1")
    if not _valid_seeds(report["seeds"]):
        raise ValueError("Source analysis requires three formal seeds")
    rows = _index(
        report["rows"],
        ("method", "recipe", "profile", "subset"),
        {(*k, s) for k in series for s in SELECTION},
    )
    for key, panel in series.items():
        parts = {s: _subset(rows[*key, s], s) for s in SELECTION}
        all_rows, *groups = parts.values()
        a, b = panel[BONES.scope], panel[FULL.scope]
        if (
            all_rows["shared_clips"] != panel["clips"]
            or not all_rows["shared_sources"] == a["source_groups"] == b["source_groups"]
            or all_rows["bones_failed"] != a["failed"]
            or all_rows["full_failed"] != b["failed"]
            or any(
                all_rows[k] != sum(g[k] for g in groups)
                for k in ("shared_clips", "shared_sources", "bones_failed", "full_failed")
            )
            or any(g["shared_clips"] != p[s + "_clips"] for s, g in list(parts.items())[1:] for p in (a, b))
        ):
            raise ValueError("Source analysis and six-policy comparison disagree")
        n = all_rows["shared_sources"]
        if n:
            for metric in ("mpjpe_mm", "root_xy_cm"):
                effect = all_rows[metric]
                supported = [(g["shared_sources"], g[metric]) for g in groups if g["shared_sources"]]
                for field in (
                    "improved",
                    "worsened",
                    "unchanged",
                    "improved_all_seeds",
                    "worsened_all_seeds",
                ):
                    if effect[field] != sum(row[field] for _, row in supported):
                        raise ValueError("Source-level outcome counts disagree across subsets")
                for i, value in enumerate(effect["seed_deltas"]):
                    if not _matches(value, sum(size * row["seed_deltas"][i] for size, row in supported) / n):
                        raise ValueError("Mean effect cannot be recovered from source counts")
            delta = b["mean_source_mpjpe_mm"] - a["mean_source_mpjpe_mm"]
            if not _matches(all_rows["mpjpe_mm"]["mean_delta"], delta):
                raise ValueError("Source effects differ from source-weighted pose means")
        panel["sources"] = parts


def _recipe_pair(row, trials, common, spec):
    a, b, recovered, lost = [
        count(row["pair_" + k]) for k in ("common_success", "common_failed", "recovered", "lost")
    ]
    if (
        row["training_set"] != spec.scope
        or row["heldout_clips"] != held.CLIPS
        or a + b + recovered + lost != held.CLIPS
        or not common <= a
        or count(row["shared_clips"]) != common
    ):
        raise ValueError("Invalid recipe comparison support")
    scores, seconds, updates = [], [], []
    for recipe, trial, failures in zip(RECIPES, trials, (b + recovered, b + lost), strict=True):
        save, step, score = (row[recipe + "_" + k] for k in ("checkpoint_s", "updates", "mpjpe_mm"))
        if (
            count(row[recipe + "_failed"]) != failures
            or failures != trial["heldout_failed"]
            or not 0 < _number(save) <= RULES["budget_s"]
            or save != trial["checkpoint_s"]
            or step != trial["updates"]
            or step is not None
            and (type(step) is not int or step < 1)
            or (score is None) != (not common)
            or common
            and _number(score) < 0
            # Scaling rows include failed prefixes in the all-motion mean.
            or spec is FULL
            and common == held.CLIPS
            and not _matches(score, trial["heldout_mpjpe_mm"])
            or spec is FULL
            and common
            and common == held.CLIPS - failures == trial["paired_clips"]
            and not _matches(score, trial["paired_mpjpe_mm"])
            # Four-method cohorts publish only their shared-success mean.
            or spec is BONES
            and common
            and common == held.CLIPS - failures == trial["shared_clips"]
            and not _matches(score, trial["shared_mpjpe_mm"])
        ):
            raise ValueError("Recipe input differs from the selected controller")
        scores.append(score)
        seconds.append(save)
        updates.append(step)
    delta = scores[1] - scores[0] if common else None
    if not _matches(row["budget30_minus_official_mpjpe_mm"], delta):
        raise ValueError("Recipe delta disagrees with paired pose errors")
    return {
        "seed": row["seed"],
        "pair": a,
        "lost": lost,
        "recovered": recovered,
        "failed": [b + recovered, b + lost],
        "scores": scores,
        "seconds": seconds,
        "updates": updates,
        "delta": delta,
    }


def _recipes(series, baseline, path):
    report = _report(path, "scaling-g1-recipes-v1")
    keys = {(m, p) for m, _, p in series if all((m, r, p) in series for r in RECIPES)}
    controls = {
        (t["method"], t["profile"], t["seed"], t["recipe"]): t
        for t in baseline["rows"]
        if t["training_set"] == FULL.scope
    }
    for (m, p), view in _recipe_views(report, keys, controls, FULL).items():
        for recipe in RECIPES:
            series[m, recipe, p]["recipes"] = view


def nabla_recipes(path, cohorts):
    """Join the held-out comparison to the two twelve-policy BONES cohorts."""
    report = _report(path, "scaling-g1-nabla-recipes-v1")
    if (
        set(cohorts) != set(RECIPES)
        or report["timing_eligible"] is not False
        or report["same_launcher"] is not False
        or report["same_training_script"] is not False
        or report["same_motion_cache"] is not True
        or report["same_residual_adapter"] is not True
    ):
        raise ValueError("Expected two verified cohorts and a descriptive NablaMimic comparison")
    method = "nablamimic"
    keys = {(method, p) for p in PROFILES}
    controls = {
        (method, p, s, recipe): rows[p, method, s]
        for recipe, rows in cohorts.items()
        for p in PROFILES
        for s in SEEDS
    }
    views = _recipe_views(report, keys, controls, BONES)
    for (_, p), view in views.items():
        # Motions passed by both 12-policy groups also passed all six Nabla policies.
        minimum = sum(controls[method, p, SEEDS[0], r]["shared_clips"] for r in RECIPES) - held.CLIPS
        if view["shared"] < minimum:
            raise ValueError("Inconsistent support across the two BONES cohorts")
    return {p: views[method, p] for p in PROFILES}


def _recipe_views(report, keys, controls, spec):
    summaries = _index(report["matched"], ("method", "profile"), keys)
    rows = _index(report["rows"], ("method", "profile", "seed"), {(*key, s) for key in keys for s in SEEDS})
    views = {}
    for (m, p), summary in summaries.items():
        shared = count(summary["shared_clips"])
        if (
            not _valid_seeds(summary["seeds"])
            or summary["heldout_clips"] != held.CLIPS
            or summary["training_set"] != spec.scope
        ):
            raise ValueError("Inconsistent recipe cohort")
        observation = [
            _recipe_pair(rows[m, p, s], [controls[m, p, s, r] for r in RECIPES], shared, spec) for s in SEEDS
        ]
        if shared < sum(r["pair"] for r in observation) - 2 * held.CLIPS:
            raise ValueError("Impossible intersection for six recipe policies")
        for field, values in (
            ("official_mpjpe_mm", [r["scores"][0] for r in observation]),
            ("budget30_mpjpe_mm", [r["scores"][1] for r in observation]),
            ("budget30_minus_official_mpjpe_mm", [r["delta"] for r in observation]),
        ):
            for prefix, func in (("mean_", mean), ("sd_", stdev)):
                if not _matches(summary[prefix + field], func(values) if shared else None):
                    raise ValueError("Inconsistent recipe mean or sample deviation")
        views[m, p] = {
            "shared": shared,
            "rows": observation,
            "delta": summary["mean_budget30_minus_official_mpjpe_mm"],
        }
    return views
