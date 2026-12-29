"""Verified G1 learning curves. Only aggregate outcomes leave the replay store."""

import re

import numpy as np

from . import study
from .compare import read
from .data import sha
from .diagnostics import benchmark_inputs, ledger
from .evaluate import SIZES
from .sim import PROFILES

METRICS = ("mpjpe_mm", "joint_mae_deg", "root_xy_cm", "target_rate_rad_s", "saturation")
PUBLIC = (*METRICS, "p95_mpjpe_mm")
_VERSION = (
    "commit",
    "adapter_sha256",
    "execution_sha256",
    "external_adapter_sha256",
    "adapter_contract_sha256",
    "full_loader_sha256",
    "party_loader_sha256",
    "nabla_adapter_sha256",
    "nabla_train_sha256",
    "native_wrapper_sha256",
)


def _inputs(run, info, split, implementations):
    if (run / "pilot.txt").exists():
        raise ValueError("Cannot include pilots")
    if info["recipe"] in ("study", "native6h"):
        return study.study_inputs(info, split, False)
    benchmark_inputs(run, info, split, implementations)
    version = {k: info[k] for k in _VERSION if info.get(k) is not None}
    if any(not re.fullmatch("[0-9a-f]{64}", v) for k, v in version.items() if k != "commit"):
        raise ValueError("Invalid training source digest")
    layout = info.get("training_reference")
    if layout not in (None, "stream", *study.LAYOUTS):
        raise ValueError("Unknown training representation")
    return {
        "method": info["method"],
        "recipe": info["recipe"],
        "scope": info["scope"],
        "budget_s": info["budget_s"],
        "implementation": version,
        "training_reference": layout,
    }


def _clocks(run, info, saves):
    if info["recipe"] != "native6h":
        return {}
    path = run / "native_timeline.json"
    data = read(path)
    if (
        sha(path) != info["native_timeline_sha256"]
        or data["timing_eligible"] is not False
        or data["final"] != saves[-1]["file"]
    ):
        raise ValueError("Inconsistent native timeline")
    trainers = {}
    prev_time = prev_update = 0
    for saved, clock in zip(saves, data["checkpoints"], strict=True):
        if (
            clock["sha256"] != saved["sha256"]
            or clock["observer_s"] != saved["seconds"]
            or not prev_time < clock["trainer_s"] <= saved["seconds"]
            or not prev_update < clock["updates"]
            or clock["file"] != saved["file"]
            or saved["file"] != f"ckpt_{clock['updates']:06d}.npz"
        ):
            raise ValueError("Native clocks differ from weight ledger")
        prev_time, prev_update = clock["trainer_s"], clock["updates"]
        trainers[saved["file"]] = prev_time
    if prev_time < info["budget_s"]:
        raise ValueError("Short native training run")
    return trainers


def _select(saves, targets, axis, limit, clocks):
    if axis in ("before", "trainer_before"):
        if axis == "trainer_before" and not clocks:
            raise ValueError("Only native runs have a verified trainer clock")
        if targets[-1] > limit:
            raise ValueError("Requested cut exceeds the clock limit")

        def elapsed(c):
            return clocks[c["file"]] if axis == "trainer_before" else c["seconds"]

        choose = [next((c for c in reversed(saves) if elapsed(c) <= t), None) for t in targets]
    else:
        indexed = {}
        for ck in saves:
            m = re.fullmatch(r"ckpt_(\d+)\.(pt|npz)", ck["file"])
            if m:
                update = int(m[1])
                if update in indexed:
                    raise ValueError("Ambiguous update in ledger")
                indexed[update] = ck
        choose = [indexed.get(t) for t in targets]
    prev = 0
    for ck in choose:
        if ck is None or not ck["seconds"] > prev:
            raise ValueError("Each target must have a distinct durable save in time order")
        prev = ck["seconds"]
        yield ck


def _measure(rows, ids, profile, common, lengths, previous):
    """Compare failures on every clip. Defer continuous metrics until the cohort is fixed."""
    values = [rows[i][profile] for i in ids]
    failed = np.array([v["failed"] for v in values], dtype=bool)
    steps = np.array([v["steps"] for v in values], dtype=np.int64)
    if np.any(~failed & (lengths > 0) & (steps != lengths)):
        raise ValueError("Inconsistent control length for the same completed motion")
    lengths[~failed] = steps[~failed]
    common &= ~failed
    summary = {
        "failed": int(failed.sum()),
        "lost": int((~previous & failed).sum()) if previous is not None else None,
        "recovered": int((previous & ~failed).sum()) if previous is not None else None,
    }
    samples = np.array([[v[k] for k in METRICS] for v in values], dtype=np.float64)
    if not np.isfinite(samples).all() or samples.min() < 0:
        raise ValueError("Invalid dev measurements")
    return summary, samples, failed


def collect(runs, store, *, updates=None, before=None, trainer_before=None):
    """One dataset and implementation, one fixed set of clips across *all* points, profiles and seeds."""
    axes = {"updates": updates, "before": before, "trainer_before": trainer_before}
    choices = [(axis, targets) for axis, targets in axes.items() if targets is not None]
    if not runs or len(choices) != 1:
        raise ValueError("Supply runs and exactly one set of updates, observer cuts or trainer cuts")
    [(axis, targets)] = choices
    if (
        len(targets) < 2
        or any(type(v) is not int or v < 1 for v in targets)
        or list(targets) != sorted(set(targets))
    ):
        raise ValueError("Expected at least two increasing positive integer targets")
    split, bounds = study.selection(store, "dev", False)
    ids = sorted({i[0] for i in bounds})
    if split["init"] != "p_init" or len(ids) != len(bounds) or len(ids) != SIZES["dev"]:
        raise ValueError("Expected the complete pinned development split")
    common = np.ones(len(ids), dtype=bool)
    lengths = np.zeros(len(ids), dtype=np.int64)
    data, runtime, implementations, by_seed = [], {}, {}, {}
    cohort = None
    for run in runs:
        info = read(run / "run.json")
        meta = _inputs(run, info, split, implementations)
        seed = info["seed"]
        if (cohort and meta != cohort) or seed in by_seed:
            raise ValueError("Duplicate seed or different datasets, implementations or budgets")
        cohort = meta
        limit = info["observer_limit_s"] if info["recipe"] == "native6h" else info["budget_s"]
        saves = ledger(run, limit)
        clocks = _clocks(run, info, saves)
        previous, points = {}, []
        selection_limit = info["budget_s"] if axis == "trainer_before" else limit
        for ck in _select(saves, targets, axis, selection_limit, clocks):
            point, rows = study.point_evidence(run, ck, info, split, set(ids), runtime)
            if clocks:
                point["trainer_s"] = clocks[ck["file"]]
            point["profiles"] = {}
            for profile in PROFILES:
                outcome, samples, previous[profile] = _measure(
                    rows, ids, profile, common, lengths, previous.get(profile)
                )
                point["profiles"][profile] = outcome
                data.append((outcome, samples))
            points.append(point)
        by_seed[seed] = points
    count = int(common.sum())
    for outcome, samples in data:
        outcome["shared"] = None
        if count:
            shared = samples[common]
            means = dict(zip(METRICS, shared.mean(axis=0).tolist(), strict=True))
            means["p95_mpjpe_mm"] = float(np.percentile(shared[:, METRICS.index("mpjpe_mm")], 95))
            outcome["shared"] = means
    return {
        "schema": "g1-learning-curve-v1",
        "diagnostic_only": True,
        "protocol": split["protocol"],
        "split": "dev",
        "ids_sha256": split["ids_sha256"],
        "fixture_sha256": split["fixture_sha256"],
        "clips": len(ids),
        **cohort,
        **runtime,
        "observer_limit_s": limit,
        "common_success": count,
        "common_steps": int(lengths[common].sum()),
        "axis": axis,
        "targets": list(targets),
        "runs": [{"seed": s, "points": points} for s, points in sorted(by_seed.items())],
    }
