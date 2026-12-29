"""Rebuild the anonymous G1 training-set scaling diagnostic from private evidence."""

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mimicplayground import adapter, compare, data, full
from mimicplayground import full_breakdown as fb
from mimicplayground import full_heldout as held
from mimicplayground.catalog import BONES, FULL
from mimicplayground.evaluate import save
from mimicplayground.score import verified_policy
from mimicplayground.sim import PROFILES
from mimicplayground.train import CKPT

SEEDS = (1, 2, 3)
METHODS = ("xmimic", "mimicnow", "partymimic")
FOUR_METHODS = (*METHODS, "nablamimic")
NABLA_REVISIONS = {
    "adapter_sha256": "same_launcher",
    "nabla_train_sha256": "same_training_script",
    "nabla_adapter_sha256": "same_residual_adapter",
    "nabla_cache_sha256": "same_motion_cache",
}
SCOPES = (BONES.scope, FULL.scope)
XML_SHA = held.XML_SHA
TRAINING = {
    BONES.scope: {
        "protocol": BONES.protocol,
        "revision": "local-v003",
        "states": full.PREFIX_STATES_SHA,
        "fixture_sha256": "1499ee5644dd5ef9854a6175ed4df85b56b3389f27df34b14a38d910814230b2",
    },
    FULL.scope: {
        "protocol": FULL.protocol,
        "revision": FULL.revision,
        "states": full.STATES_SHA,
        "fixture_sha256": full.FIXTURE_SHA,
        "index_sha256": full.INDEX_SHA,
        "names_sha256": full.NAMES_SHA,
    },
}


def checkpoint(run, *, allow_nabla=False, implementations=None):
    """Bind the method and training set to the last observed durable checkpoint and its export."""
    info = compare.read(run / "run.json")
    scope, method, seed, recipe = (info[k] for k in ("scope", "method", "seed", "recipe"))
    if (
        scope not in TRAINING
        or any(info[k] != v for k, v in TRAINING[scope].items())
        or method not in (FOUR_METHODS if allow_nabla else METHODS)
        or method == "nablamimic"
        and (scope != BONES.scope or seed not in SEEDS)
        or type(seed) is not int
        or seed not in (0, *SEEDS)
        or recipe not in ("official", "budget30")
        or info["status"] != "completed"
        or info["budget_s"] != 1800
        or "H100" not in info["gpu"]
        or not 78000 <= int(info["gpu"].split(",")[1]) <= 84000
        or info.get("timing_eligible") is False
        or (run / "pilot.txt").exists()
    ):
        raise ValueError("Invalid training identity, hardware or recipe")
    # Full and BONES can require different loaders. Within each training set a
    # change of representation or source between seeds invalidates the comparison.
    adapter.identify(info, {} if implementations is None else implementations.setdefault(scope, {}))
    records = compare.read(run / "checkpoints.json")
    seen, previous = set(), 0
    for record in records:
        name = record["file"]
        if not CKPT.fullmatch(name) or name in seen or not previous < record["seconds"] <= info["budget_s"]:
            raise ValueError("Invalid checkpoint names or timing")
        seen.add(name)
        previous = record["seconds"]
    if not records:
        raise ValueError("No observed checkpoint")
    record = records[-1]
    name = record["file"]
    if data.sha(run / "weights" / name) != record["sha256"]:
        raise ValueError("Missing or changed final checkpoint")
    match = re.fullmatch(r"ckpt_(\d+)\.(?:pt|npz)", name)
    updates = int(match[1]) if match else None
    timing = run / "weights/timing.json"
    if method == "mimicnow" and name == "final.pt" and timing.is_file():
        final = compare.read(timing)
        if (
            final["seed"] != seed
            or Path(final["checkpoint_path"]).name != name
            or type(final["iteration"]) is not int
            or final["iteration"] < 1
            or final["deadline_s"] != (900 if recipe == "official" else 1800)
            or not 0 < final["process_to_checkpoint_s"] <= record["seconds"]
        ):
            raise ValueError("MimicNow timing record differs from the observed run")
        updates = final["iteration"]
    if method == "xmimic" and (not updates or recipe == "official" and updates != 1150):
        raise ValueError("Unexpected XMimic update count")
    policy = verified_policy(run / "eval" / name, record)
    if method == "nablamimic":
        from mimicplayground.full_nabla import verify

        verify(run, info, record, policy)
    return (
        (method, recipe, seed, scope),
        info["commit"],
        data.sha(policy),
        {
            "checkpoint_s": record["seconds"],
            "updates": updates,
        },
    )


def load_trials(manifest, store, *, allow_nabla=False, nabla_versions=False):
    """Allow disjoint profile exports for the same policy. All trials use one simulator identity."""
    implementations = {}

    def read_run(run, item):
        key, commit, digest, training = checkpoint(
            run, allow_nabla=allow_nabla or nabla_versions, implementations=implementations
        )
        if nabla_versions:
            info = compare.read(run / "run.json")
            training["revisions"] = {k: info.get(k) for k in NABLA_REVISIONS}
        return key, commit, digest, training

    motions, trials, _ = load_evidence(manifest, store, read_run)
    return motions, trials


def load_evidence(manifest, store, read_run):
    """Apply the same selection, export, simulator and per-clip checks to each report."""
    return load_entries(manifest.parent, compare.read(manifest), store, read_run)


def load_entries(root, entries, store, read_run):
    """Validate one set of policies and replays, including one cut of a multi-cut manifest."""
    policies, runs, trials, commits = set(), set(), {}, {}
    identity = None
    for item in entries:
        key, commit, policy, training = read_run(root / item["run"], item)
        if key in runs or not item["replays"]:
            raise ValueError("Supply each run once with at least one held-out replay")
        if commit != commits.setdefault(key[0], commit) or policy in policies:
            raise ValueError("Different upstream revisions or repeated exported policy")
        runs.add(key)
        policies.add(policy)
        for path in item["replays"]:
            folder = root / path
            header = compare.read(folder / "summary.json")
            if header["protocol"] != held.PROTOCOL or header["split"] != "all296":
                raise ValueError("This diagnostic requires the all296 held-out split")
            summary, motions, rows = fb.evidence(store, folder)
            keys = (*compare.IDENTITY, "ids_sha256", "selection_sha256", "training_index_sha256")
            current = {k: summary[k] for k in keys}
            if identity is None:
                identity = current
            if current != identity or summary["policy_sha256"] != policy or summary["xml_sha256"] != XML_SHA:
                raise ValueError("Incompatible policies or simulation identities")
            for profile in summary["profiles"]:
                index = (*key, profile)
                if index in trials:
                    raise ValueError("Duplicate method, recipe, seed, training set and profile")
                trials[index] = (training, rows)
    if not trials:
        raise ValueError("Expected at least one complete pair of replays")
    return motions, trials, identity


def means(motions, rows, profile, ids):
    """All IDs are explicit, so each paired mean uses the same denominator on both sides."""
    if not ids:
        return {"clips": 0, "mpjpe_mm": None}
    groups = fb.summarize(motions, {i: rows[i] for i in ids}, profile)
    result = {"clips": len(ids)}
    for key in ("mpjpe_mm", "joint_mae_deg", "root_xy_cm"):
        result[key] = statistics.mean(rows[i][profile][key] for i in ids)
    for measure in ("source", "qpos"):
        group = groups[f"extension_{measure}_macro"]
        result[f"{measure}_groups"] = group["groups"]
        result[f"{measure}_mpjpe_mm"] = group["mpjpe_mm"]
    for subset, values in groups["by_subset"].items():
        result[f"{subset}_clips"] = values["clips"]
        result[f"{subset}_mpjpe_mm"] = values["mpjpe_mm"]
    return result


def matched_seeds(motions, group, profile, tag):
    """Use one common success set for all six policies. Keep seed zero out of every statistic."""
    if not all((seed, scope) in group for seed in SEEDS for scope in SCOPES):
        return []
    common = [
        i
        for i in range(len(motions))
        if all(not group[seed, scope][1][i][profile]["failed"] for seed in SEEDS for scope in SCOPES)
    ]
    records = []
    for scope in SCOPES:
        rows = [means(motions, group[s, scope][1], profile, common) for s in SEEDS]
        result = {**tag, "training_set": scope, "seeds": list(SEEDS)}
        for k, v in rows[0].items():
            if k.endswith(("clips", "groups")) or v is None:
                result[k] = v
            else:
                values = [r[k] for r in rows]
                result[f"mean_{k}"] = statistics.mean(values)
                result[f"sd_{k}"] = statistics.stdev(values)
        records.append(result)
    return records


def identity(schema):
    return {
        "schema": schema,
        "diagnostic_only": True,
        "protocol": held.PROTOCOL,
        "split": "all296",
        "selection_sha256": held.SELECTION_SHA,
        "xml_sha256": XML_SHA,
    }


def summarize(motions, trials):
    rows, pairs, matched = [], [], []
    groups = defaultdict(dict)
    for (method, recipe, seed, scope, profile), trial in trials.items():
        groups[method, recipe, profile][seed, scope] = trial
    for (method, recipe, profile), group in sorted(groups.items()):
        tag = {"method": method, "recipe": recipe, "profile": profile}
        for seed in sorted({s for s, _ in group}):
            if not all((seed, scope) in group for scope in SCOPES):
                raise ValueError("Pair each method, recipe, seed and profile across both training sets")
            a, b = (group[seed, scope][1] for scope in SCOPES)
            result = fb.paired_coverage(a, b, profile)
            common = [i for i in sorted(a) if not a[i][profile]["failed"] and not b[i][profile]["failed"]]
            scores = result.pop("paired")
            delta = scores["candidate"]["mpjpe_mm"] - scores["baseline"]["mpjpe_mm"] if scores else None
            pairs.append({**tag, "seed": seed, **result, "full_minus_bones_mpjpe_mm": delta})
            for scope in SCOPES:
                training, trial = group[seed, scope]
                failed = sum(trial[i][profile]["failed"] for i in trial)
                row = {
                    **tag,
                    "seed": seed,
                    "training_set": scope,
                    **training,
                    "heldout_failed": failed,
                    "heldout_success": 1 - failed / len(trial),
                }
                for prefix, ids in (("heldout", sorted(trial)), ("paired", common)):
                    for k, v in means(motions, trial, profile, ids).items():
                        row[f"{prefix}_{k}"] = v
                rows.append(row)
        matched.extend(matched_seeds(motions, group, profile, tag))
    return {
        **identity("scaling-g1-v1"),
        "rows": rows,
        "pairs": pairs,
        "matched": matched,
    }


def _source_effect(shared, group, profile, metric):
    """Average the paired difference within each source before weighting sources equally."""
    if not shared:
        return None
    changes = []
    for ids in shared.values():
        per_seed = []
        for seed in SEEDS:
            a, b = (group[seed, scope] for scope in SCOPES)
            per_seed.append(statistics.mean(b[i][profile][metric] - a[i][profile][metric] for i in ids))
        changes.append(per_seed)
    means = [statistics.mean(row) for row in changes]
    leave_one_out = None
    if len(means) > 1:
        # Removing the largest or smallest effect bounds every one-source omission.
        leave_one_out = []
        for extreme in (max(means), min(means)):
            rest = means.copy()
            rest.remove(extreme)
            leave_one_out.append(statistics.mean(rest))
    return {
        "seed_deltas": [statistics.mean(values) for values in zip(*changes, strict=True)],
        "mean_delta": statistics.mean(means),
        "median_delta": statistics.median(means),
        "leave_one_out": leave_one_out,
        "improved": sum(m < 0 for m in means),
        "unchanged": sum(m == 0 for m in means),
        "worsened": sum(m > 0 for m in means),
        "improved_all_seeds": sum(max(row) < 0 for row in changes),
        "worsened_all_seeds": sum(min(row) > 0 for row in changes),
    }


def sources(motions, trials):
    """Report the balance of gains and losses on each six-policy success intersection."""
    groups = defaultdict(dict)
    for (method, recipe, seed, scope, profile), (_, rows) in trials.items():
        if seed in SEEDS:
            groups[method, recipe, profile][seed, scope] = rows
    expected = {(s, scope) for s in SEEDS for scope in SCOPES}
    if not groups or any(group.keys() != expected for group in groups.values()):
        raise ValueError("Each source comparison needs three complete pairs")
    rows = []
    for (method, recipe, profile), group in sorted(groups.items()):
        for subset in ("all", *full.SUBSETS):
            ids = [i for i, c in enumerate(motions) if subset == "all" or c["subset"] == subset]
            shared = defaultdict(list)
            for i in ids:
                if not any(trajectory[i][profile]["failed"] for trajectory in group.values()):
                    shared[motions[i]["source_sha256"]].append(i)
            failed = [
                sum(group[s, scope][i][profile]["failed"] for i in ids for s in SEEDS) for scope in SCOPES
            ]
            rows.append(
                {
                    "method": method,
                    "recipe": recipe,
                    "profile": profile,
                    "subset": subset,
                    "total_clips": len(ids),
                    "shared_clips": sum(map(len, shared.values())),
                    "total_sources": len({motions[i]["source_sha256"] for i in ids}),
                    "shared_sources": len(shared),
                    "bones_failed": failed[0],
                    "full_failed": failed[1],
                    "mpjpe_mm": _source_effect(shared, group, profile, "mpjpe_mm"),
                    "root_xy_cm": _source_effect(shared, group, profile, "root_xy_cm"),
                }
            )
    return {**identity("scaling-g1-sources-v1"), "seeds": list(SEEDS), "rows": rows}


def recipes(motions, trials):
    """Compare the two Full-323K recipes on one success set shared by all six policies."""
    return {
        **identity("scaling-g1-recipes-v1"),
        **_recipe_scores(motions, trials, FULL.scope),
    }


def nabla_recipes(motions, trials):
    """Describe two BONES schedules independently of the version-matched rankings."""
    expected = {
        ("nablamimic", recipe, seed, BONES.scope, profile)
        for recipe in ("official", "budget30")
        for seed in SEEDS
        for profile in PROFILES
    }
    if trials.keys() != expected:
        raise ValueError("Supply both NablaMimic BONES recipes, seeds 1–3 and all profiles")
    versions = {}
    for (_, recipe, _, _, _), (training, _) in trials.items():
        revisions = training["revisions"]
        if any(not re.fullmatch("[0-9a-f]{64}", revisions.get(k) or "") for k in NABLA_REVISIONS):
            raise ValueError("Missing NablaMimic training revision")
        if versions.setdefault(recipe, revisions) != revisions:
            raise ValueError("NablaMimic revision changed within a recipe")
    flags = {v: versions["official"][k] == versions["budget30"][k] for k, v in NABLA_REVISIONS.items()}
    if not flags["same_residual_adapter"] or not flags["same_motion_cache"]:
        raise ValueError("NablaMimic residual adapter or motion cache changed")
    return {
        **identity("scaling-g1-nabla-recipes-v1"),
        "timing_eligible": False,
        **flags,
        **_recipe_scores(motions, trials, BONES.scope),
    }


def _recipe_scores(motions, trials, training_set):
    groups = defaultdict(dict)
    for (method, recipe, seed, scope, profile), trial in trials.items():
        if scope == training_set and seed in SEEDS:
            groups[method, profile][seed, recipe] = trial
    names = ("official", "budget30")
    expected = {(s, recipe) for s in SEEDS for recipe in names}
    if not groups or any(group.keys() != expected for group in groups.values()):
        raise ValueError("Recipe comparisons require both Full-323K recipes for seeds 1, 2 and 3")
    rows, matched = [], []
    for (method, profile), group in sorted(groups.items()):
        common = [
            i
            for i in range(len(motions))
            if all(not observations[i][profile]["failed"] for _, observations in group.values())
        ]
        tag = {
            "method": method,
            "training_set": training_set,
            "profile": profile,
            "heldout_clips": len(motions),
            "shared_clips": len(common),
        }
        seed_rows = []
        for seed in SEEDS:
            row = {**tag, "seed": seed}
            a, b = (group[seed, recipe][1] for recipe in names)
            coverage = fb.paired_coverage(a, b, profile)
            for key in ("common_success", "common_failed", "recovered", "lost"):
                row[f"pair_{key}"] = coverage[key]
            for recipe in names:
                training, observations = group[seed, recipe]
                row[f"{recipe}_updates"] = training["updates"]
                row[f"{recipe}_checkpoint_s"] = training["checkpoint_s"]
                row[f"{recipe}_failed"] = sum(r[profile]["failed"] for r in observations.values())
                row[f"{recipe}_mpjpe_mm"] = (
                    statistics.mean(observations[i][profile]["mpjpe_mm"] for i in common) if common else None
                )
            row["budget30_minus_official_mpjpe_mm"] = (
                row["budget30_mpjpe_mm"] - row["official_mpjpe_mm"] if common else None
            )
            seed_rows.append(row)
        aggregate = {**tag, "seeds": list(SEEDS)}
        for k in ("official_mpjpe_mm", "budget30_mpjpe_mm", "budget30_minus_official_mpjpe_mm"):
            values = [r[k] for r in seed_rows]
            aggregate[f"mean_{k}"] = statistics.mean(values) if common else None
            aggregate[f"sd_{k}"] = statistics.stdev(values) if common else None
        matched.append(aggregate)
        rows.extend(seed_rows)
    return {"rows": rows, "matched": matched}


def cohort(motions, trials, *, four=False):
    """Intersect all formal seeds and all included trackers separately for each profile."""
    groups = {(scope, recipe) for _, recipe, _, scope, _ in trials}
    if len(groups) != 1:
        raise ValueError("Each cohort needs exactly one training set and recipe")
    scope, recipe = groups.pop()
    if four and scope != BONES.scope:
        raise ValueError("The four-method cohort requires BONES-SEED")
    methods = FOUR_METHODS if four else METHODS
    expected = {
        (method, recipe, seed, scope, profile) for method in methods for seed in SEEDS for profile in PROFILES
    }
    if trials.keys() != expected:
        count = "four" if four else "three"
        raise ValueError(f"A cohort needs all {count} methods, seeds 1–3 and all three profiles")
    rows, matched = [], []
    for profile in PROFILES:
        group = {(m, s): trials[m, recipe, s, scope, profile] for m in methods for s in SEEDS}
        common = [
            i
            for i in range(len(motions))
            if all(not observations[i][profile]["failed"] for _, observations in group.values())
        ]
        for method in methods:
            tag = {"training_set": scope, "recipe": recipe, "method": method, "profile": profile}
            seed_rows = []
            for seed in SEEDS:
                training, observations = group[method, seed]
                failures = sum(r[profile]["failed"] for r in observations.values())
                shared = means(motions, observations, profile, common)
                seed_rows.append(
                    {
                        **tag,
                        "seed": seed,
                        **training,
                        "heldout_clips": len(motions),
                        "heldout_failed": failures,
                        "heldout_success": 1 - failures / len(motions),
                        **{f"shared_{k}": v for k, v in shared.items()},
                    }
                )
            rows.extend(seed_rows)
            total = len(motions) * len(SEEDS)
            failed = sum(r["heldout_failed"] for r in seed_rows)
            scores = [r["shared_mpjpe_mm"] for r in seed_rows]
            matched.append(
                {
                    **tag,
                    "seeds": list(SEEDS),
                    "heldout_rollouts": total,
                    "heldout_failed": failed,
                    "heldout_success": 1 - failed / total,
                    "shared_clips": len(common),
                    "mean_shared_mpjpe_mm": statistics.mean(scores) if common else None,
                    "sd_shared_mpjpe_mm": statistics.stdev(scores) if common else None,
                    "median_checkpoint_s": statistics.median(r["checkpoint_s"] for r in seed_rows),
                }
            )
    return {
        **identity("scaling-g1-cohort-v1"),
        "scope": "unseen_sources",
        "training_set": scope,
        "recipe": recipe,
        "methods": list(methods),
        "seeds": list(SEEDS),
        "profiles": list(PROFILES),
        "rows": rows,
        "matched": matched,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--store", required=True, type=Path)
    p.add_argument("--out", type=Path)
    views = p.add_mutually_exclusive_group()
    views.add_argument("--sources", action="store_true", help="Count source-level gains on shared successes")
    views.add_argument("--recipes", action="store_true", help="Compare official and budget30 on Full-323K")
    views.add_argument(
        "--nabla-recipes", action="store_true", help="Describe both NablaMimic BONES schedules"
    )
    views.add_argument("--cohort", action="store_true", help="Compare three trackers on common successes")
    views.add_argument("--cohort-four", action="store_true", help="Include NablaMimic on BONES-SEED only")
    args = p.parse_args()
    trials = load_trials(
        args.manifest,
        args.store,
        allow_nabla=args.cohort_four,
        nabla_versions=args.nabla_recipes,
    )
    if args.nabla_recipes:
        result = nabla_recipes(*trials)
    elif args.cohort or args.cohort_four:
        result = cohort(*trials, four=args.cohort_four)
    elif args.sources:
        result = sources(*trials)
    else:
        result = recipes(*trials) if args.recipes else summarize(*trials)
    if args.out:
        save(args.out, result)
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
