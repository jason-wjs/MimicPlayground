"""Private, resumable CPU follow-up. Never emit a scorable replay directory."""

import math
from pathlib import Path

import numpy as np

from . import evaluate, final_pairs, recipe_consistency, recipe_strata, shards
from . import recipe_draws as draws
from .catalog import BONES
from .compare import read
from .data import sha
from .nominations import _failure, selection_digest
from .replay_queue import await_memory

BATCH = 96


def fingerprint(path):
    original = read(path / "summary.json")
    onnx = path.parent / "policy.onnx"
    if sha(onnx) != original["policy_sha256"] or original["batch"] != BATCH:
        raise ValueError("Changed policy or unexpected original batch size")
    check = sha(onnx.with_suffix(".check.npz"))
    if original.get("check_sha256", check) != check:
        raise ValueError("Changed parity fixture")
    return {"policy_sha256": original["policy_sha256"], "check_sha256": check}


def _batch(job, timings=None):
    xml, onnx, store, draw, bounds, profiles = job
    # The frozen evaluator slices by lo and hi. Only Episode's RNG and row key
    # see the shifted integer. Restore the real ID before sealing the batch.
    offset = draw * BONES.clips
    shifted = [(i + offset, *rest) for i, *rest in bounds]
    rows = evaluate._batch((xml, onnx, store, shifted, profiles))
    for row, (i, *_) in zip(rows, bounds, strict=True):
        if row["id"] != i + offset:
            raise ValueError("Invalid dynamics stream")
        row["id"] = i
    return rows


def _measurement(row, bound):
    i, lo, hi, _ = bound
    m = row["dr"]
    value = m["mpjpe_mm"]
    # Episode.metrics returns np.float64. A recovered batch contains Python floats.
    if isinstance(value, np.floating):
        value = float(value)
    if row["id"] != i or type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("Invalid dynamics measurement")
    return [i, None if _failure(m, hi - lo - 1) else value]


def replay(dest, inputs, config, bounds, guard):
    """Recover partial batches or verify the digest and order of a complete private result."""
    if not dest.exists():
        with shards.publication(dest, inputs, BATCH, 1) as (target, journal):
            size = journal.size
            jobs = (
                (*config, inputs["draw"], bounds[i : i + size], ("dr",)) for i in range(0, len(bounds), size)
            )
            batches = shards.run_batches(jobs, _batch, 1, None, journal, guard)
            rows = (row for batch in batches for row in batch)
            measurements = [_measurement(row, b) for row, b in zip(rows, bounds, strict=True)]
            evaluate.save(target / "values.json", measurements)
            evaluate.save(target / "meta.json", {"inputs": inputs, "sha256": sha(target / "values.json")})
    meta = read(dest / "meta.json")
    if meta["inputs"] != inputs:
        raise ValueError("Different dynamics inputs, use a new private directory")
    if sha(dest / "values.json") != meta["sha256"]:
        raise ValueError("Private replay digest mismatch")
    values = read(dest / "values.json")
    if [i for i, _ in values] != [b[0] for b in bounds]:
        raise ValueError("Unexpected matched motion order")
    return np.asarray([v for _, v in values], dtype=float)


def _sample(args, policies, digest, guard):
    consistency = read(args.consistency)
    if (
        consistency["schema"] != recipe_consistency.SCHEMA
        or consistency["scope"] != BONES.scope
        or consistency["method"] != args.method
        or consistency["policies_sha256"] != digest
    ):
        raise ValueError("Select the original six-policy BONES comparison")
    bounds, steps, z = recipe_strata.references(args.store, policies[0][0])
    measurements = []
    for path, policy in zip(args.replays, policies, strict=True):
        guard()
        ((v, f),) = final_pairs.measure([path], [policy])
        measurements.append(np.where(f["dr"], np.nan, v["dr"][:, 0]))
    original = np.stack(measurements)
    pairs = draws.match(steps, z, original)
    expected = recipe_consistency._summary(consistency["profiles"]["dr"])
    shared = int(np.count_nonzero(~np.isnan(original).any(axis=0)))
    if shared != expected["common"] or len(pairs) != expected["minimum_mm"]["5"][1]:
        raise ValueError("Unexpected matched study population")
    ids = pairs.ravel()
    description = {
        "common": shared,
        "pairs_sha256": selection_digest(ids),
        "steps_per_policy": int(steps[ids].sum()),
        **draws.balance(pairs, steps, z),
    }
    return description, [bounds[i] for i in ids], original[:, ids]


def collect(args, ranked):
    def guard():
        await_memory(4096, 120, options=args)

    guard()
    policies, digest = recipe_consistency._policies(ranked, BONES.scope, args.method)
    manifest = policies[0][0]
    runtime = {
        "xml_sha256": sha(args.xml),
        "mujoco": evaluate.mujoco.__version__,
        "ort": evaluate.onnxruntime.__version__,
    }
    if any(manifest[k] != v for k, v in runtime.items()):
        raise ValueError("Different G1 XML or inference runtime")
    if any(read(p / "summary.json").get("numpy", np.__version__) != np.__version__ for p in args.replays):
        raise ValueError("Changed replay NumPy version")
    stamps = [fingerprint(path) for path in args.replays]
    sample, bounds, original = _sample(args, policies, digest, guard)
    runtime.update(
        numpy=np.__version__,
        implementation={
            name: sha(Path(__file__).with_name(name))
            for name in ("g1.py", "sim.py", "evaluate.py", "shards.py", "nabla.py", "recipe_draw_replay.py")
        },
    )
    report = {
        "schema": draws.SCHEMA,
        "scope": BONES.scope,
        "method": args.method,
        "policies_sha256": digest,
        "sample": sample,
        "runtime": runtime,
    }
    args.private.mkdir(mode=0o700, parents=True, exist_ok=True)
    plan = args.private / "plan.json"
    if plan.exists():
        if read(plan) != report:
            raise ValueError("Changed matched study plan, use a fresh private directory")
    else:
        evaluate.save(plan, report)
    # Equal lengths retain motion ID order, as in the original full selection.
    order = sorted(range(len(bounds)), key=lambda i: (bounds[i][1] - bounds[i][2], bounds[i][0]))
    sorted_bounds = [bounds[i] for i in order]
    restore = np.argsort(order)
    outcomes, failures = [], []
    for draw in range(4):
        errors = []
        for k, (path, stamp) in enumerate(zip(args.replays, stamps, strict=True)):
            guard()
            if fingerprint(path) != stamp:
                raise ValueError("Policy or fixture changed during replay")
            config = args.xml, path.parent / "policy.onnx", args.store
            dest = args.private / f"draw-{draw}" / f"policy-{k}"
            row = replay(dest, report | stamp | {"draw": draw, "slot": k}, config, sorted_bounds, guard)
            errors.append(row[restore])
        measurements = np.stack(errors)
        if draw:
            outcomes.append(draws.outcome(measurements))
            failures.append(np.isnan(measurements).sum(axis=1).tolist())
        else:
            repeat = draws.repeat_check(original, measurements)
    return report | {"repeat": repeat, "failures": failures, **draws.frequencies(np.stack(outcomes))}
