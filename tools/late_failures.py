"""Trace the final losses after a certified pass using exact full-library neighbors."""

import argparse
import json
from collections import Counter
from functools import partial
from pathlib import Path

from mimicplayground import batch_order, boards, evaluate, nominations, score
from mimicplayground.compare import RULES, read
from mimicplayground.data import sha
from mimicplayground.diagnostics import benchmark_inputs
from tools import batch_context


def history(targets, failures):
    """Count changes by save. Do not publish the identities of individual motions."""
    if not targets or not failures or any(not f <= targets for f in failures):
        raise ValueError("Expected a nonempty history on the selected motions only")
    seen, recovered = set(), set()
    changes = []
    for i, current in enumerate(failures):
        previous = failures[i - 1] if i else current
        changes.append(
            {
                "failed": len(current),
                "lost": len(current - previous),
                "recovered": len(previous - current),
                "first_failure": len(current - seen),
            }
        )
        seen.update(current)
        recovered.update(previous - current)
    suffix = failures[-1].copy()
    for i in reversed(range(len(failures))):
        previous = failures[i - 1] if i else set()
        changes[i]["suffix_start"] = len(suffix - previous)
        suffix.intersection_update(previous)
    counts = Counter(i for group in failures for i in group)
    hist = Counter(counts[i] for i in targets)
    return {
        "ever_failed": len(seen),
        "ever_recovered": len(recovered),
        "failed_saves": [hist[n] for n in range(len(failures) + 1)],
    }, changes


def _full(run, stage, ck, info, env, identity, lengths):
    folder = run / "eval" / ck["file"]
    meta, rows = boards.replay_evidence(folder, stage, ck, info)
    if (
        any(meta.get(k) != v for k, v in identity.items())
        or any(meta.get(k) != v for k, v in env.items() if k in meta or k not in ("numpy", "implementation"))
        or ("check_sha256" in meta and meta["check_sha256"] != sha(folder / "policy.check.npz"))
        or not batch_order.valid_size(meta["batch"])
        or rows.keys() != lengths.keys()
    ):
        raise ValueError("Incompatible full-library replay")
    for _ in batch_order.groups(rows, meta["batch"], lengths):
        pass
    return meta, {i for i, row in rows.items() if nominations._failure(row["nominal"], lengths[i])}


def collect(reference, runs, store, xml):
    identity, bounds = evaluate.selection(store, "full", False)
    lengths = {i: end - start - 1 for i, start, end, _ in bounds}
    env, methods = batch_context.runtime(xml), {}
    info = read(reference / "run.json")
    benchmark_inputs(reference, info, identity, methods)
    ledger = boards.checkpoint_ledger(reference, info["budget_s"])
    first, _ = batch_context.before(boards.nominal_trace(reference))
    if first >= len(ledger) or info["seed"] not in RULES["formal_seeds"]:
        raise ValueError("Expected a formal run with a later measured save")
    last = ledger[-1]
    base, targets = _full(reference, "final", last, info, env, identity, lengths)
    if not targets or sha(reference / "weights" / last["file"]) != last["sha256"]:
        raise ValueError("Expected a verified final checkpoint with nominal failures")
    library = batch_context.Library(bounds, base["batch"])
    groups = library.groups(targets)
    results = {}
    for run in runs:
        metadata = read(run / "run.json")
        benchmark_inputs(run, metadata, identity, methods)
        seed = metadata["seed"]
        saves = boards.checkpoint_ledger(run, metadata["budget_s"])
        if (
            seed not in RULES["formal_seeds"]
            or seed in results
            or any(metadata[k] != info[k] for k in ("recipe", "method"))
            or len(saves) != len(ledger)
            or [r["file"] for r in saves[first - 1 :]] != [r["file"] for r in ledger[first - 1 :]]
            or (seed == info["seed"]) != (run.resolve() == reference.resolve())
        ):
            raise ValueError("Expected distinct seeds with matching method, recipe and checkpoint schedule")
        timeline, failures = [], []
        clips = steps = 0
        for pos, ck in enumerate(saves[first - 1 :], first):
            if sha(run / "weights" / ck["file"]) != ck["sha256"]:
                raise ValueError("Training checkpoint changed")
            folder = run / "eval" / ck["file"]
            onnx = score.verified_policy(folder, ck, metadata)
            stage = next(
                (s for s in ("final", "nominal") if (folder / s / "summary.json").is_file()), "batch"
            )
            if stage == "batch":
                if pos == len(ledger) or (seed == info["seed"] and pos == first):
                    raise ValueError("Missing complete endpoint")
                evaluate._worker.cache_clear()
                simulate = partial(batch_context._simulate, xml, onnx, store)
                observed, cost = batch_context.check(library, targets, simulate, stop=False)
                clips += cost["clips"]
                steps += cost["steps"]
                failed = {i for i, v in observed.items() if v["failed"]}
            else:
                if seed == info["seed"] and pos == len(ledger):
                    meta, all_failed = base, targets
                else:
                    meta, all_failed = _full(run, stage, ck, metadata, env, identity, lengths)
                if meta["batch"] != base["batch"] or (seed == info["seed"] and pos == first and all_failed):
                    raise ValueError("Different reference batch size or inconsistent first pass")
                failed = targets & all_failed
            failures.append(failed)
            timeline.append(
                {
                    "save": pos,
                    "seconds": ck["seconds"],
                    "stage": stage,
                    "checkpoint_sha256": ck["sha256"],
                    "policy_sha256": sha(onnx),
                }
            )
        summary, changes = history(targets, failures)
        results[seed] = {
            "seed": seed,
            "clips": clips,
            "steps": steps,
            **summary,
            "timeline": [stamp | change for stamp, change in zip(timeline, changes, strict=True)],
        }
    return {
        "schema": "g1-late-failures-v1",
        "diagnostic_only": True,
        **env,
        "protocol": identity["protocol"],
        "fixture_sha256": identity["fixture_sha256"],
        "method": info["method"],
        "recipe": info["recipe"],
        "reference_seed": info["seed"],
        "reference_policy_sha256": base["policy_sha256"],
        "first_pass": first,
        "last_save": len(ledger),
        "batch": base["batch"],
        "groups": len(groups),
        "targets": len(targets),
        "planned_steps": sum(lengths[b[0]] for g in groups for b in g),
        "runs": [results[i] for i in sorted(results)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--xml", type=Path, required=True)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(collect(args.reference, args.runs, args.store, args.xml), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
