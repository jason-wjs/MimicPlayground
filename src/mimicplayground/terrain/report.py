"""Matched, diagnostic-only terrain transfer. The flat v1 leaderboard has a different denominator."""

from collections import Counter
from itertools import combinations

import numpy as np

from ..evaluate import save
from ..shards import publication
from . import queue, replay
from .freeze import PROTOCOL
from .scenes import SCENES, digest

METHODS = ("xmimic", "mimicnow", "partymimic", "nablamimic", "flashmimic-sprint-88")
CONTRASTS = tuple(combinations(METHODS, 2))
RUN_FIELDS = ("run_sha256", "ledger_sha256", "flat_summary_sha256", "final_policy_sha256", "interface")
DRAWS = 2000
BOOTSTRAP = {"unit": "actor_suffix_proxy", "draws": DRAWS, "seed": 42, "percentiles": [2.5, 97.5]}
MIN_SHARED = 20
QUALITY = ("mpjpe_mm", "upper_mm", "lower_mm", "joint_mae_deg")


def _groups():
    for key in SCENES:
        yield key, [key]
    families = dict.fromkeys(s.family for s in SCENES.values() if s.level)
    for family in families:
        yield family, [k for k, s in SCENES.items() if s.family == family]
    for panel in ("core", "probe"):
        yield panel, [k for k, s in SCENES.items() if s.panel == panel and s.level]


def _weights(selected):
    # Reuse the very same resampled clusters across all seeds, arms and scene levels.
    groups, index = np.unique([r["actor"] for r in selected], return_inverse=True)
    rng = np.random.default_rng(BOOTSTRAP["seed"])
    multiplicities = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=DRAWS)
    w = multiplicities[:, index]
    return w / w.sum(axis=1, keepdims=True)


def _interval(weights, observations):
    by_motion = observations.mean(axis=(0, 1))
    return np.percentile(weights @ by_motion, BOOTSTRAP["percentiles"]).tolist()


def _column(rows, key):
    return np.array([r[key] for r in rows.flat]).reshape(rows.shape)


def _summary(rows, passed, flat, weights, seeds):
    both = int((passed & flat).sum())
    lost = int((~passed & flat).sum())
    gained = int((passed & ~flat).sum())
    failures = Counter(r["reason"] for r in rows.flat if not r["passed"])
    stances = sum(r["stances"] for r in rows.flat)
    supported = sum(r["supported"] for r in rows.flat)
    load = sum(r["load_n_sum"] for r in rows.flat)
    slip = sum(r["slip_cm_s"] * r["load_n_sum"] for r in rows.flat if r["load_n_sum"])
    return {
        "n": rows.size,
        "passed": int(passed.sum()),
        "rate": float(passed.mean()),
        "interval": _interval(weights, passed),
        "seed_rates": {str(k): float(values.mean()) for k, values in zip(seeds, passed, strict=True)},
        "failures": dict(sorted(failures.items())),
        "paired": {
            "both": both,
            "lost": lost,
            "gained": gained,
            "neither": rows.size - both - lost - gained,
            "net_loss": (lost - gained) / rows.size,
            "loss_interval": _interval(weights, flat.astype(float) - passed),
            "drop_given_flat": lost / (both + lost) if both + lost else None,
        },
        "survived": int(_column(rows, "survived").sum()),
        "crossed": int(_column(rows, "crossed").sum()),
        "stable": int(_column(rows, "stable").sum()),
        "mean_route_progress": float(_column(rows, "route_progress").mean()),
        "interacted": None if rows.flat[0]["scene"] == "flat" else int(_column(rows, "interacted").sum()),
        "wall_hits": int(_column(rows, "wall_hit").sum()),
        "stances": stances,
        "supported": supported,
        "support_rate": supported / stances if stances else None,
        "slip_cm_s": slip / load if load else None,
        "loaded_foot_frames": sum(r["loaded_foot_frames"] for r in rows.flat),
        "load_n_sum": load,
    }


def _shared(rows, common, keys):
    # A large union of motions must not hide a level without enough paired successes.
    counts = dict(zip(keys, common.sum(axis=1).tolist(), strict=True))
    qualified = sum(n >= MIN_SHARED for n in counts.values())
    means = None
    if qualified == len(keys):
        means = {}
        for method, values in zip(METHODS, rows, strict=True):
            levels = [values[:, i, mask] for i, mask in enumerate(common)]
            means[method] = {
                k: float(np.mean([_column(level, k).mean() for level in levels])) for k in QUALITY
            }
    return {
        "motions": int(common.any(axis=0).sum()),
        "pairs": sum(counts.values()),
        "scene_pairs": counts,
        "qualified_scenes": qualified,
        "means": means,
    }


def _matrix(selected, measurements, seeds):
    if seeds not in ([1], [1, 2, 3]):
        raise ValueError("Use the preregistered pilot seed or all three seeds")
    if set(measurements) != {(m, s) for m in METHODS for s in seeds}:
        raise ValueError("Expected a complete matched five-policy cohort")
    pairs = [(k, r["id"]) for k in SCENES for r in selected]
    if any([(v["scene"], v["id"]) for v in values] != pairs for values in measurements.values()):
        raise ValueError("Missing, duplicated or misaligned scene and motion pairs")
    data = np.array([[measurements[m, s] for s in seeds] for m in METHODS], dtype=object)
    return data.reshape(len(METHODS), len(seeds), len(SCENES), len(selected))


def outcomes(selected, measurements, seeds):
    return _column(_matrix(selected, measurements, seeds), "passed")


def _contrasts(core, flat, weights, seeds):
    """Paired differences for the primary eight scenes and the change in gap from flat."""
    results = []
    for left, right in CONTRASTS:
        a, b = METHODS.index(left), METHODS.index(right)
        delta = core[a].astype(float) - core[b]
        transfer = delta - (flat[a].astype(float) - flat[b])
        results.append(
            {
                "left": left,
                "right": right,
                "n": delta.size,
                "left_only": int((delta > 0).sum()),
                "right_only": int((delta < 0).sum()),
                "difference": float(delta.mean()),
                "interval": _interval(weights, delta),
                "seed_differences": {
                    str(k): float(values.mean()) for k, values in zip(seeds, delta, strict=True)
                },
                "change_from_flat": float(transfer.mean()),
                "change_interval": _interval(weights, transfer),
            }
        )
    return results


def summarize(selected, measurements, seeds):
    data = _matrix(selected, measurements, seeds)
    passed = _column(data, "passed")
    flat = passed[:, :, :1]
    weights = _weights(selected)
    cells = {}
    for group, keys in _groups():
        indices = [list(SCENES).index(k) for k in keys]
        rows = data[:, :, indices]
        success = passed[:, :, indices]
        if group == "core":
            comparisons = _contrasts(success, flat, weights, seeds)
        common = (success & flat).all(axis=(0, 1))
        cells[group] = {
            "scenes": keys,
            "methods": {
                m: _summary(rows[i], success[i], flat[i], weights, seeds) for i, m in enumerate(METHODS)
            },
            "shared": _shared(rows, common, keys),
        }
    return {
        "seeds": seeds,
        "methods": list(METHODS),
        "motions": len(selected),
        "trials": data.size,
        "core_with_flat": sum(s.panel == "core" for s in SCENES.values())
        * len(selected)
        * len(METHODS)
        * len(seeds),
        "bootstrap": dict(BOOTSTRAP),
        "min_shared_motions": MIN_SHARED,
        "core_contrasts": comparisons,
        "cells": cells,
    }


def check_slices(slices):
    """Each curve must follow exactly the same training run and successive timed saves."""
    if set(slices) not in ({1800}, {600, 1200, 1800}):
        raise ValueError("Use the final sweep or all three time slices")
    fields = ("training", *RUN_FIELDS)
    expected = {(p["method"], p["seed"]): p for p in slices[1800]}
    seen = set()
    for cutoff, policies in slices.items():
        rows = {(p["method"], p["seed"]): p for p in policies}
        if not rows or len(rows) != len(policies) or rows.keys() != expected.keys():
            raise ValueError("Mismatched or duplicate methods and seeds in time slices")
        for key, row in rows.items():
            final = expected[key]
            if (
                row["cutoff_s"] != cutoff
                or not queue.fresh_save(cutoff, row["seconds"])
                or final["policy_sha256"] != final["final_policy_sha256"]
                or row["policy_sha256"] in seen
                or any(row[k] != final[k] for k in fields)
            ):
                raise ValueError("Mismatched training identities or checkpoint times")
            seen.add(row["policy_sha256"])


def changes(selected, before, after):
    weights = _weights(selected)
    result = {}
    for key, scenes in _groups():
        idx = [list(SCENES).index(k) for k in scenes]
        result[key] = {}
        for i, method in enumerate(METHODS):
            delta = after[i][:, idx].astype(float) - before[i][:, idx]
            result[key][method] = {
                "n": delta.size,
                "gained": int((delta > 0).sum()),
                "lost": int((delta < 0).sum()),
                "change": float(delta.mean()),
                "interval": _interval(weights, delta),
            }
    return result


def _panel(bundle, spec, root, seeds, cohort, release_trace_cache):
    measurements = {}
    sources = []
    for policy in cohort["policies"]:
        if policy["seed"] not in seeds:
            continue
        folder = root / queue.label(policy)
        result, rows = replay.audit(bundle, spec, folder)
        if result["inputs"]["policy"] != policy:
            raise ValueError("Terrain measurements do not belong to the enrolled cohort")
        if release_trace_cache:
            queue.release_cache(folder)
        measurements[policy["method"], policy["seed"]] = rows
        sources.append(
            {
                **{
                    k: policy[k]
                    for k in (
                        "method",
                        "seed",
                        "seconds",
                        "interface",
                        "policy_sha256",
                        "final_policy_sha256",
                        "export_sha256",
                        "flat_summary_sha256",
                        "checkpoint_sha256",
                        "check_sha256",
                        "onnx_max_abs_error",
                    )
                },
                "training_sha256": digest(policy["training"]),
                "run_sha256": policy["run_sha256"],
                "ledger_sha256": policy["ledger_sha256"],
                **{
                    k: result[k]
                    for k in ("count", "steps", "trace_sha256", "trials_sha256", "v1_flat_checks")
                },
            }
        )
    return (
        {
            "cohort_sha256": cohort["cohort_sha256"],
            "policies": sources,
            **summarize(spec["selection"], measurements, seeds),
        },
        outcomes(spec["selection"], measurements, seeds),
    )


def compare(bundle, spec, roots, seeds, out, *, release_trace_cache=False):
    from . import release

    cohorts = [queue.read_cohort(root, spec["manifest_sha256"]) for root in roots]
    cutoffs = [c["policies"][0]["cutoff_s"] for c in cohorts]
    if len(set(cutoffs)) != len(cutoffs):
        raise ValueError("Duplicate sweep time")
    check_slices({k: c["policies"] for k, c in zip(cutoffs, cohorts, strict=True)})
    panels, results = {}, {}
    for k, cohort, root in sorted(zip(cutoffs, cohorts, roots, strict=True)):
        panels[str(k)], results[k] = _panel(bundle, spec, root, seeds, cohort, release_trace_cache)
    inputs = replay._inputs(spec, None)
    summary = {
        "protocol": PROTOCOL,
        "diagnostic_only": True,
        "budget_s": 1800,
        "sensor": "blind",
        "manifest_sha256": spec["manifest_sha256"],
        "selection_sha256": spec["selection_sha256"],
        "source": spec["source"],
        "coverage": spec["coverage"],
        "mujoco": spec["mujoco"],
        "xml_sha256": spec["xml_sha256"],
        "numpy": spec["numpy"],
        "ort": replay.ort.__version__,
        "batch": 1,
        "scenes": spec["scenes"],
        "rules": spec["rules"],
        "implementation": spec["implementation"],
        "replay": {k: inputs[k] for k in ("runner_sha256", "journal_sha256", "transaction_sha256", "chunk")},
        "seeds": seeds,
        "panels": panels,
        "trials": sum(p["trials"] for p in panels.values()),
        "changes": {
            f"{a}-{b}": changes(spec["selection"], results[a], results[b])
            for a in results
            for b in results
            if a < b
        },
    }
    release.check(summary)
    with publication(out, None, 1, 1) as (target, _):
        save(target / "summary.json", summary)
        release.dashboard(target, target / "index.html")
    return {
        "diagnostic_only": True,
        "seeds": seeds,
        "trials": summary["trials"],
        "core_with_flat_at_30_min": panels["1800"]["core_with_flat"],
        "content_sha256": digest(summary),
    }
