"""Test nominal exclusions with the exact neighbors from a full-library CPU replay."""

import argparse
import json
from functools import partial
from pathlib import Path

from mimicplayground import batch_order, boards, early_stop, evaluate, nominations
from mimicplayground.compare import read
from mimicplayground.data import sha
from mimicplayground.diagnostics import benchmark_inputs
from tools import witness_pairs

BATCH = 96


class Library:
    def __init__(self, bounds, batch=BATCH):
        if batch < 1 or any(i != b[0] for i, b in enumerate(bounds)):
            raise ValueError("Expected the complete library in global ID order")
        self.batch = batch
        # Same stable duration sort as evaluate.evaluate, before selecting any group.
        self.ordered = sorted(bounds, key=lambda b: b[1] - b[2])
        self.locations = {b[0]: pos // batch for pos, b in enumerate(self.ordered)}

    def groups(self, ids):
        if not ids or not ids <= self.locations.keys():
            raise ValueError("Expected a nonempty set of library motions")
        starts = sorted({self.locations[i] * self.batch for i in ids})
        blocks = [self.ordered[i : i + self.batch] for i in starts]
        return sorted(blocks, key=lambda group: sum(b[2] - b[1] - 1 for b in group))


def check(library, targets, run, *, stop):
    observed = {}
    cost = {"batches": 0, "clips": 0, "steps": 0}
    for batch in library.groups(targets):
        results = run(batch)
        if results.keys() != {b[0] for b in batch}:
            raise ValueError("Missing or extra motion in full batch")
        for i, start, end, _ in batch:
            nominations._failure(results[i], end - start - 1)
            if i in targets:
                observed[i] = results[i]
        cost["batches"] += 1
        cost["clips"] += len(batch)
        cost["steps"] += sum(v["steps"] for v in results.values())
        if stop and any(v["failed"] for v in observed.values()):
            break
    return observed, cost


def before(trace):
    pending = []
    for pos, point in enumerate(trace, start=1):
        if not point["failure_floor"]:
            if point["full_nominal"]:
                return pos, pending
            break
        if not point["full_nominal"]:
            pending.append(pos)
    raise ValueError("A first complete pass must already be certified")


def runtime(xml):
    return {
        "xml_sha256": sha(xml),
        "mujoco": evaluate.mujoco.__version__,
        "ort": evaluate.onnxruntime.__version__,
        "numpy": evaluate.np.__version__,
        "implementation": {
            name: sha(Path(evaluate.__file__).with_name(name))
            for name in ("g1.py", "sim.py", "evaluate.py", "shards.py", "nabla.py")
        },
    }


def _read(folder, stage, ck, info, env, bounds, frozen=None):
    meta, rows = boards.replay_evidence(folder, stage, ck, info, expected_ids=frozen[1] if frozen else None)
    if frozen and (meta.get("nomination_sha256") != frozen[0] or meta.get("witness_split") != "candidates"):
        raise ValueError("Different nomination list")
    if any(meta.get(k) != v for k, v in env.items() if k in meta or k not in ("numpy", "implementation")):
        raise ValueError("Different replay environment")
    values = {i: r["nominal"] for i, r in rows.items()}
    if "library_batch" in meta:
        batch_order.verify(meta, rows, {i: end - start - 1 for i, start, end, _ in bounds})
    if early_stop.stopped(meta):
        early_stop.verify_library(meta, rows, {i: end - start - 1 for i, start, end, _ in bounds})
    else:
        for i, v in values.items():
            nominations._failure(v, bounds[i][2] - bounds[i][1] - 1)
    return meta, values


def _repeat(meta, recorded, bounds, run):
    # Candidate lists contain sorted global IDs. Sorting them by duration is stable.
    ordered = sorted([bounds[i] for i in sorted(recorded)], key=lambda b: b[1] - b[2])
    size = meta["batch"]
    if type(size) is not int or size < 1:
        raise ValueError("Invalid effective batch size")
    for pos in range(0, len(ordered), size):
        group = ordered[pos : pos + size]
        if run(group) != {b[0]: recorded[b[0]] for b in group}:
            raise ValueError("Original screen did not repeat exactly")


def _simulate(xml, onnx, store, bounds):
    rows = evaluate._batch((xml, onnx, store, bounds, ("nominal",)))
    result = {r["id"]: r["nominal"] for r in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate ID in batch")
    return result


def _targets(evidence, mode, allowed):
    if mode == "flips":
        (_, a), (_, b) = evidence
        return {i for i in a if a[i]["failed"] != b[i]["failed"]}
    failed = {i for _, rows in evidence for i, v in rows.items() if v["failed"]}
    if mode == "near" and not allowed < len(failed) <= allowed + 4:
        return set()
    if not failed:
        raise ValueError("Missing evidence on an excluded save")
    return failed


def collect(runs, store, xml, *, flips=None, near=None):
    if flips and near:
        raise ValueError("Choose one check")
    identity, bounds = evaluate.selection(store, "full", False)
    library = Library(bounds)
    env = runtime(xml)
    mode = "flips" if flips else "near" if near else "before"
    frozen = []
    for path in flips or ([near] if near else []):
        digest, data = nominations._read_list(path)
        ids = nominations._verified_ids(data, identity, bounds, env["xml_sha256"])
        frozen.append((digest, set(ids)))
    if flips and not frozen[0][1] < frozen[1][1]:
        raise ValueError("Expected a strict subset of the larger list")
    results, methods = {}, {}
    for run in runs:
        info = read(run / "run.json")
        spec = benchmark_inputs(run, info, identity, methods.setdefault(info["recipe"], {}))
        key = info["recipe"], info["method"], info["seed"]
        if key in results:
            raise ValueError("Duplicate run")
        ledger = boards.checkpoint_ledger(run, info["budget_s"])
        out = {k: info[k] for k in ("method", "recipe", "seed")}
        out.update(saves=len(ledger), checks=[])
        if mode == "before":
            trace = boards.nominal_trace(run)
            out["first_pass"], positions = before(trace)
        elif mode == "flips":
            positions = range(1, len(ledger) + 1)
        else:
            positions = range(1, len(ledger))
        for pos in positions:
            ck = ledger[pos - 1]
            folder = run / "eval" / ck["file"]
            if frozen:
                stages = [witness_pairs._stage(folder, digest) for digest, _ in frozen]
                if mode == "flips" and not all(stages):
                    continue
                if not all(stages):
                    raise ValueError("Missing earlier screen")
                sources = zip(stages, frozen, strict=True)
            else:
                sources = (
                    (name, None)
                    for _, name in boards._submissions(folder, ("quick", "dev", "screen", "tail", "witness"))
                )
            evidence = [
                _read(folder, stage, ck, info, env, bounds, selection) for stage, selection in sources
            ]
            targets = _targets(evidence, mode, spec.milestones["99.99"])
            if not targets:
                continue
            if sha(run / "weights" / ck["file"]) != ck["sha256"]:
                raise ValueError("Changed checkpoint")

            simulate = partial(_simulate, xml, folder / "policy.onnx", store)
            if mode == "flips":
                for meta, recorded in evidence:
                    evaluate._worker.cache_clear()
                    _repeat(meta, recorded, bounds, simulate)
            evaluate._worker.cache_clear()
            observed, cost = check(library, targets, simulate, stop=mode == "before")
            record = {
                "save": pos,
                "seconds": ck["seconds"],
                "selected": len(targets),
                "tested": len(observed),
                "failed": sum(v["failed"] for v in observed.values()),
                "target_steps": sum(v["steps"] for v in observed.values()),
                "legacy": any("implementation" not in m or "numpy" not in m for m, _ in evidence),
                **cost,
            }
            if mode == "flips":
                for name, (_, old) in zip(("smaller", "larger"), evidence, strict=True):
                    record["matches_" + name] = sum(
                        v["failed"] == old[i]["failed"] for i, v in observed.items()
                    )
            out["checks"].append(record)
        results[key] = out
    if not any(r["checks"] for r in results.values()):
        raise ValueError("No applicable saves")
    return {
        "schema": "g1-batch-context-v1",
        "diagnostic_only": True,
        "mode": mode,
        "batch": BATCH,
        "protocol": identity["protocol"],
        "fixture_sha256": identity["fixture_sha256"],
        "lists": [len(ids) for _, ids in frozen],
        **env,
        "runs": [results[k] for k in sorted(results)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--xml", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--flips",
        nargs=2,
        type=Path,
        metavar=("SMALLER", "LARGER"),
        help="Repeat both screens and recheck disagreements in the original library order",
    )
    mode.add_argument(
        "--near", type=Path, help="Check earlier screens with 1–4 failures above the 99.99%% limit"
    )
    mode.add_argument(
        "--before-pass", action="store_true", help="Check subset exclusions before the first 100%% pass"
    )
    args = parser.parse_args()
    data = collect(args.runs, args.store, args.xml, flips=args.flips, near=args.near)
    print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
