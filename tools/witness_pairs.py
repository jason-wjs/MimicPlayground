"""Compare two frozen nominal screens on every saved policy that used both lists."""

import argparse
import json
from pathlib import Path

from mimicplayground import nominations
from mimicplayground.boards import checkpoint_ledger, replay_evidence
from mimicplayground.compare import read
from mimicplayground.data import sha
from mimicplayground.diagnostics import benchmark_inputs
from mimicplayground.evaluate import selection
from mimicplayground.subset_check import compare_replays


def _stage(folder, digest):
    named = folder / ("witness-" + digest)
    first = folder / "witness" / "summary.json"
    original = first.is_file() and read(first).get("nomination_sha256") == digest
    if named.exists():
        if original or not (named / "summary.json").is_file():
            raise ValueError("Duplicate or incomplete witness directory")
        return named.name
    return "witness" if original else None


def collect(runs, store, xml, smaller, larger):
    identity, bounds = selection(store, "full", False)
    xml_digest = sha(xml)
    lists = []
    for path in (smaller, larger):
        digest, data = nominations._read_list(path)
        ids = nominations._verified_ids(data, identity, bounds, xml_digest)
        lists.append((digest, set(ids)))
    if not lists[0][1] < lists[1][1]:
        raise ValueError("Expected a strict subset of the larger nomination list")
    lengths = {i: end - start - 1 for i, start, end, _ in bounds if i in lists[1][1]}
    del bounds

    results, methods, runtime = {}, {}, None
    for run in runs:
        info = read(run / "run.json")
        benchmark_inputs(run, info, identity, methods.setdefault(info["recipe"], {}))
        key = info["recipe"], info["method"], info["seed"]
        if key in results:
            raise ValueError("Duplicate method, recipe and seed")
        ledger = checkpoint_ledger(run, info["budget_s"])
        row = {k: info[k] for k in ("method", "recipe", "seed")}
        row.update(saves=len(ledger), only_smaller=0, only_larger=0, pairs=[])
        for index, ck in enumerate(ledger, start=1):
            folder = run / "eval" / ck["file"]
            stages = [_stage(folder, digest) for digest, _ in lists]
            if not all(stages):
                if any(stages):
                    row["only_smaller" if stages[0] else "only_larger"] += 1
                continue
            if sha(run / "weights" / ck["file"]) != ck["sha256"]:
                raise ValueError("Changed checkpoint")
            evidence = []
            for stage, (digest, ids) in zip(stages, lists, strict=True):
                meta, samples = replay_evidence(folder, stage, ck, info, expected_ids=ids)
                if (
                    meta.get("nomination_sha256") != digest
                    or meta.get("witness_split") != "candidates"
                    or meta["xml_sha256"] != xml_digest
                ):
                    raise ValueError("Replay differs from the frozen nomination list")
                evidence.append((meta, samples))
            (a, first), (b, second) = evidence
            engine, missing, metrics = compare_replays(folder, a, first, b, second, lengths)
            if runtime is not None and engine != runtime:
                raise ValueError("Different evaluator versions across saves")
            runtime = engine
            changes = metrics["nominal"]
            row["pairs"].append(
                {
                    "save": index,
                    "seconds": ck["seconds"],
                    "smaller_batch": a["batch"],
                    "larger_batch": b["batch"],
                    "missing_metadata": missing,
                    "failed_smaller_only": changes.pop("subset_only"),
                    "failed_larger_only": changes.pop("full_only"),
                    **changes,
                }
            )
        results[key] = row
    if runtime is None:
        raise ValueError("No checkpoint was screened with both lists")
    return {
        "schema": "g1-witness-pairs-v1",
        "diagnostic_only": True,
        "protocol": identity["protocol"],
        "fixture_sha256": identity["fixture_sha256"],
        **runtime,
        "smaller": len(lists[0][1]),
        "larger": len(lists[1][1]),
        "runs": [results[key] for key in sorted(results)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    for flag in ("--store", "--xml", "--smaller", "--larger"):
        parser.add_argument(flag, required=True, type=Path)
    args = parser.parse_args()
    result = collect(args.runs, args.store, args.xml, args.smaller, args.larger)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
