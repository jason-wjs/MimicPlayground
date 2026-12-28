"""Summarize repeated XMimic comparisons as medians of within-seed changes."""

import argparse
from pathlib import Path
from statistics import median

from .compare import IDENTITY, read
from .evaluate import save
from .research_pair import evidence, paired_trial


def settings(path, trial):
    _, run, args, _ = evidence(path)
    args.pop("seed")
    replay = read(path / "summary.json")
    return (
        run["commit"],
        run["gpu"],
        run.get("overrides", {}),
        args,
        trial["change"],
        trial["updates"],
        trial["motion_set_sha256"],
        set(trial["profiles"]),
        tuple(replay.get(k) for k in (*IDENTITY, "scope", "split", "ids_sha256")),
    )


def summarize(rows):
    """Only report a median when every replicate has a paired observation."""
    metrics = set.intersection(*(set(row["delta"]) for row in rows))
    result = {
        "common_success": [row["common_success"] for row in rows],
        "failed_delta": [row["failed_delta"] for row in rows],
        "median_delta": {k: median(row["delta"][k] for row in rows) for k in sorted(metrics)},
    }
    if all("delta" in row.get("excess_mpjpe_mm", {}) for row in rows):
        result["median_delta"]["excess_mpjpe_mm"] = median(row["excess_mpjpe_mm"]["delta"] for row in rows)
    return result


def paired_cohort(pairs):
    trials = []
    expected = None
    for before, after in pairs:
        trial = paired_trial(before, after)
        current = settings(before, trial)
        if expected is not None and current != expected:
            raise ValueError("Training settings, intervention or replay selection differ between seeds")
        trials.append(trial)
        expected = current
    trials.sort(key=lambda row: row["seed"])
    seeds = [row["seed"] for row in trials]
    if len(trials) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("A cohort requires at least two pairs with distinct seeds")
    first = trials[0]
    return {
        "seeds": seeds,
        "change": first["change"],
        "updates": first["updates"],
        "summary": {name: summarize([row["profiles"][name] for row in trials]) for name in first["profiles"]},
        "trials": trials,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, action="append", type=Path, required=True, metavar=("BASE", "NEW"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = paired_cohort(args.pair)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, result)


if __name__ == "__main__":
    main()
