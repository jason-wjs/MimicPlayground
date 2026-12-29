"""Compare transfer over the four prespecified observer cuts, using the same successful clips."""

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.scaling_g1_v1 import build, long3600
from mimicplayground import compare, data
from mimicplayground.boards import checkpoint_ledger
from mimicplayground.evaluate import save
from mimicplayground.score import verified_digest

CUTS = (900, 1800, 2700, 3600)
METRICS = ("mpjpe_mm", "root_xy_cm")


def _means(observations, profile, ids):
    return {
        metric: statistics.mean(observations[i][profile][metric] for i in ids) if ids else None
        for metric in METRICS
    }


def _group(history, method, profile, seeds):
    group = {
        (s, t, scope): history[t][method, "study", s, scope, profile]
        for s in seeds
        for t in CUTS
        for scope in build.SCOPES
    }
    supports = {}
    rows, pairs, matched = [], [], []
    tag = {"method": method, "profile": profile, "recipe": "study"}
    for seed in seeds:
        observations = [rows for (s, _, _), (_, rows) in group.items() if s == seed]
        shared = sorted(
            set.intersection(
                *({i for i, m in trial.items() if not m[profile]["failed"]} for trial in observations)
            )
        )
        supports[seed] = shared
        for cut in CUTS:
            key = {**tag, "seed": seed, "cut_s": cut}
            a, b = (group[seed, cut, scope][1] for scope in build.SCOPES)
            coverage = build.fb.paired_coverage(a, b, profile)
            pairs.append(
                {
                    **key,
                    "same_gpu": True,
                    "same_cache_start": True,
                    **{k: coverage[k] for k in ("common_success", "common_failed", "recovered", "lost")},
                }
            )
            for scope in build.SCOPES:
                training, trial = group[seed, cut, scope]
                failed = sum(item[profile]["failed"] for item in trial.values())
                rows.append(
                    {
                        **key,
                        **training,
                        "training_set": scope,
                        "heldout_clips": len(trial),
                        "heldout_failed": failed,
                        "heldout_success": 1 - failed / len(trial),
                        "shared_clips": len(shared),
                        **{f"shared_{k}": v for k, v in _means(trial, profile, shared).items()},
                    }
                )
    if seeds == list(build.SEEDS):
        common = sorted(set.intersection(*(set(supports[s]) for s in seeds)))
        for cut in CUTS:
            for scope in build.SCOPES:
                samples = [_means(group[seed, cut, scope][1], profile, common) for seed in seeds]
                entry = {**tag, "cut_s": cut, "training_set": scope, "seeds": seeds, "clips": len(common)}
                for metric in METRICS:
                    values = [sample[metric] for sample in samples]
                    entry[f"mean_{metric}"] = statistics.mean(values) if common else None
                    entry[f"sd_{metric}"] = statistics.stdev(values) if common else None
                matched.append(entry)
    return rows, pairs, matched


def report(motions, history, identity, checked):
    if set(history) != set(CUTS) or len(motions) != build.held.CLIPS:
        raise ValueError("Expected all four observer cuts and the complete held-out library")
    header = long3600.metadata(history[3600], identity, checked)
    for cut in CUTS[:-1]:
        if history[cut].keys() != history[3600].keys():
            raise ValueError("Missing policy or profile at an observer cut")
    rows, pairs, matched = [], [], []
    for method, seeds in header["seeds_by_method"].items():
        if seeds:
            for profile in build.PROFILES:
                r, p, m = _group(history, method, profile, seeds)
                rows.extend(r)
                pairs.extend(p)
                matched.extend(m)
    return {
        **header,
        "schema": "scaling-g1-long-curve-v1",
        "study": "long3600-history",
        "cuts": list(CUTS),
        "rows": rows,
        "pairs": pairs,
        "matched": matched,
    }


def checkpoints(run, private):
    """Follow the last durable save at each cut. Filenames never define the observer time."""
    terminal = long3600.checkpoint(run, private)
    key, commit, _, final = terminal
    info = compare.read(run / "run.json")
    files = compare.read(run / "training-archive.json")["files"]
    ledger = checkpoint_ledger(run, long3600.BUDGET)
    records = {}
    previous = 0
    for cut in CUTS:
        record = next((s for s in reversed(ledger) if s["seconds"] <= cut), None)
        if record is None or record["seconds"] <= previous:
            raise ValueError("Each observer cut needs a distinct timed checkpoint")
        previous = record["seconds"]
        if cut == long3600.BUDGET:
            if previous != final["checkpoint_s"] or record["sha256"] != final["checkpoint_sha256"]:
                raise ValueError("Final checkpoint changed during verification")
            records[cut] = terminal
            continue
        name = record["file"]
        weight = run / "weights" / name
        if (
            files.get(f"weights/{name}") != {"bytes": weight.stat().st_size, "sha256": record["sha256"]}
            or data.sha(weight) != record["sha256"]
        ):
            raise ValueError("Archived weight differs from the observer ledger")
        if info["method"] == "partymimic":
            match = re.fullmatch(r"ckpt_(\d+)\.pt", name)
            if not match or int(match[1]) == 0:
                raise ValueError("Expected a numbered PartyMimic checkpoint")
            updates = int(match[1])
        else:
            if not re.fullmatch(r"at_\d+s\.pt", name):
                raise ValueError("Expected a timed MimicNow checkpoint")
            updates = None
        digest = verified_digest(run / "eval" / name, record, info)
        row = {
            "checkpoint_s": previous,
            "updates": updates,
            "training_reference": final["training_reference"],
            "policy_sha256": digest,
            "checkpoint_sha256": record["sha256"],
        }
        records[cut] = key, commit, digest, row
    return records


def generate(manifest, store):
    private, records, history = {}, {}, {}
    entries = compare.read(manifest)
    for item in entries:
        run = manifest.parent / item["run"]
        if run in records or set(item["replays"]) != {str(c) for c in CUTS}:
            raise ValueError("Supply each training run once with all four observer cuts")
        records[run] = checkpoints(run, private)
    checked = long3600.paired(private)
    identity = None
    for cut in CUTS:
        selected = [{"run": r["run"], "replays": r["replays"][str(cut)]} for r in entries]

        def read_run(run, item, cut=cut):
            return records[run][cut]

        motions, history[cut], current = build.load_entries(manifest.parent, selected, store, read_run)
        if identity is not None and current != identity:
            raise ValueError("Simulator or held-out selection changed across observer cuts")
        identity = current
    return report(motions, history, identity, checked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = generate(args.manifest, args.store)
    if args.out:
        save(args.out, result)
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
