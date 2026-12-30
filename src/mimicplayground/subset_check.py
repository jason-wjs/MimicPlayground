"""Compare a completed subset with the same policy's independent full-library outcomes."""

import json

from . import batch_order, early_stop
from .boards import checkpoint_ledger, replay_evidence
from .compare import IDENTITY, read
from .data import sha
from .diagnostics import benchmark_inputs
from .evaluate import selection
from .nominations import _failure, selection_digest, valid_digest
from .sim import PROFILES

FIXED = ("quick", "dev", "screen")
OPTIONAL = ("check_sha256", "implementation", "numpy")


def _overlap(sample, all_rows, profile, failed):
    paired = {"both_failed": 0, "both_passed": 0, "subset_only": 0, "full_only": 0}
    changed = steps = 0
    errors = {"mpjpe_mm": 0.0, "root_xy_cm": 0.0}
    for i, row in sample.items():
        a, b = row[profile], all_rows[i][profile]
        if a["failed"] == b["failed"]:
            key = "both_failed" if a["failed"] else "both_passed"
        else:
            key = "subset_only" if a["failed"] else "full_only"
        paired[key] += 1
        changed += a != b
        steps += a["steps"] != b["steps"]
        for field, largest in errors.items():
            errors[field] = max(largest, abs(a[field] - b[field]))
    return {
        **paired,
        "outside_failed": failed - paired["both_failed"] - paired["full_only"],
        "changed": changed,
        "step_changes": steps,
        "max_mpjpe_delta_mm": errors["mpjpe_mm"],
        "max_root_delta_cm": errors["root_xy_cm"],
    }


def _measure(run, info, checkpoint, subset, reference, identity, lengths, fixed):
    ledger = checkpoint_ledger(run, info["budget_s"])
    ck = ledger[-1] if checkpoint is None else next((r for r in ledger if r["file"] == checkpoint), None)
    if not ck or sha(run / "weights" / ck["file"]) != ck["sha256"]:
        raise ValueError("Unknown or changed checkpoint")
    folder = run / "eval" / ck["file"]
    subset_meta, ids = fixed or ({}, None)
    part, sample = replay_evidence(folder, subset, ck, info, expected_ids=ids)
    if early_stop.stopped(part):
        early_stop.verify_library(part, sample, lengths)
    elif fixed is None:
        subset_meta = {"ids_sha256": selection_digest(sorted(sample))}
    if any(part.get(k) != v for k, v in subset_meta.items()):
        raise ValueError("Different subset selection")
    full, rows = replay_evidence(folder, reference, ck, info)
    if part.get("split") == early_stop.PREFIX and part["batch"] != full["batch"]:
        raise ValueError("Different full replay batch size")
    if "library_batch" in part:
        batch_order.verify(part, sample, lengths)
        if part["library_batch"] != full["batch"]:
            raise ValueError("Different full replay batch size")
    if any(full.get(k) != v for k, v in identity.items()):
        raise ValueError("Different policy, library or evaluator")
    environment, missing, profiles = compare_replays(folder, part, sample, full, rows, lengths)
    return environment, {
        **{key: info[key] for key in ("method", "recipe", "seed")},
        "checkpoint_sha256": ck["sha256"],
        "seconds": ck["seconds"],
        "policy_sha256": full["policy_sha256"],
        "subset_count": len(sample),
        "full_count": len(rows),
        "subset_batch": part["batch"],
        "full_batch": full["batch"],
        "missing_metadata": missing,
        "profiles": profiles,
    }


def compare_replays(folder, part, sample, full, rows, lengths):
    """Compare verified replays when the second selection contains every ID in the first."""
    if (
        not sample.keys() <= rows.keys()
        or any(part[k] != full[k] for k in (*IDENTITY, "policy_sha256"))
        or not valid_digest(full["xml_sha256"])
        or any(k in full and k in part and full[k] != part[k] for k in OPTIONAL)
        or any(type(d["batch"]) is not int or d["batch"] < 1 for d in (part, full))
    ):
        raise ValueError("Different policy, library or evaluator")
    if any("check_sha256" in d for d in (part, full)):
        parity = sha(folder / "policy.check.npz")
        if any(d.get("check_sha256", parity) != parity for d in (part, full)):
            raise ValueError("Different ONNX parity fixture")
    environment = {k: full[k] for k in ("xml_sha256", "mujoco", "ort")}
    for data in (sample, rows):
        for i, profiles in data.items():
            for value in profiles.values():
                _failure(value, lengths[i])
    missing = [k for k in OPTIONAL if k not in part or k not in full]
    return (
        environment,
        missing,
        {
            p: _overlap(sample, rows, p, full["profiles"][p]["failed"])
            for p in PROFILES
            if p in full["profiles"] and p in part["profiles"]
        },
    )


def collect(runs, store, *, subset="dev", reference="final", checkpoint=None):
    if (
        not runs
        or reference not in ("nominal", "final")
        or (
            subset not in (*FIXED, "tail", "witness", early_stop.PREFIX)
            and not (subset.startswith("witness-") and valid_digest(subset[8:]))
        )
    ):
        raise ValueError("Expected a subset and a complete replay stage")
    identity, bounds = selection(store, "full", False)
    lengths = {i: end - start - 1 for i, start, end, _ in bounds}
    del bounds
    fixed = None
    if subset in FIXED:
        spec, bounds = selection(store, subset, False)
        fixed = spec, {i for i, *_ in bounds}
    seen, methods, results = set(), {}, []
    runtime = None
    for run in runs:
        info = read(run / "run.json")
        benchmark_inputs(run, info, identity, methods.setdefault(info["recipe"], {}))
        key = info["method"], info["recipe"], info["seed"]
        if key in seen:
            raise ValueError("Duplicate method, recipe and seed")
        seen.add(key)
        actual, row = _measure(run, info, checkpoint, subset, reference, identity, lengths, fixed)
        if runtime is not None and runtime != actual:
            raise ValueError("Incompatible evaluator versions across policies")
        runtime = actual
        results.append(row)
    return {
        "schema": "g1-subset-check-v1",
        "diagnostic_only": True,
        "protocol": identity["protocol"],
        "fixture_sha256": identity["fixture_sha256"],
        **runtime,
        "subset": subset.split("-")[0],
        "reference": reference,
        "runs": sorted(results, key=lambda r: (r["recipe"], r["method"], r["seed"])),
    }


def publish(args):
    if args.out.exists() or args.out.is_symlink():
        raise ValueError("Choose an unused output file")
    report = collect(
        args.runs, args.store, subset=args.subset, reference=args.reference, checkpoint=args.checkpoint
    )
    encoded = json.dumps(report, indent=2, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        f.write(encoded + "\n")
    return {"policies": len(report["runs"]), "out": str(args.out)}
