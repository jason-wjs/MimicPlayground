"""Rebuild the independent one-hour BONES and Full transfer study from private archives."""

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.scaling_g1_v1 import build
from mimicplayground import compare, data, diagnostics, execution, study, study_cache
from mimicplayground.catalog import BONES, FULL, for_scope
from mimicplayground.evaluate import save
from mimicplayground.score import verified_digest

SCHEMA = "scaling-g1-long3600-v1"
BUDGET = 3600
LAYOUT = {"mimicnow": "stream", "partymimic": "stream-fp32"}
UPSTREAM = {
    "mimicnow": "5b88138e0ceebb16f29b692da0d216090c216c86",
    "partymimic": "8ee98945a36b4c4bd4288ba686989ec2029b3112",
}


# The crossover order is fixed before evaluating either method (docs/execution.md).
FIRST = {
    "mimicnow": (FULL.scope, FULL.scope, BONES.scope),
    "partymimic": (BONES.scope, BONES.scope, FULL.scope),
}


@dataclass(frozen=True)
class _Control:
    run: Path
    uuid: str
    setup: tuple[dict, dict]
    started: float
    finished: float


def metadata(trials, identity, checked):
    """Require a complete pair of policies, profiles and private controls for every seed."""
    seeds = {m: sorted({k[2] for k in trials if k[0] == m}) for m in LAYOUT}
    expected = {
        (m, "study", s, scope, profile)
        for m, values in seeds.items()
        for s in values
        for scope in build.SCOPES
        for profile in build.PROFILES
    }
    if (
        not expected
        or trials.keys() != expected
        or any(values != list(build.SEEDS[: len(values)]) for values in seeds.values())
        or checked != {(m, s) for m, values in seeds.items() for s in values}
    ):
        raise ValueError("Supply verified pairs on all profiles for consecutive seeds starting at 1")
    return {
        **build.identity(SCHEMA),
        **identity,
        "study": "long3600",
        "timing_eligible": False,
        "training_sets": build.TRAINING,
        "budget_s": BUDGET,
        "seeds_by_method": seeds,
        "complete": all(values == list(build.SEEDS) for values in seeds.values()),
        "profiles": list(build.PROFILES),
    }


def report(motions, trials, identity, checked):
    """Publish paired seeds as they finish. Each six-way aggregate needs its own three seeds."""
    header = metadata(trials, identity, checked)
    summary = build.summarize(motions, trials)
    for pair in summary["pairs"]:
        pair.update(same_gpu=True, same_cache_start=True)
    return {**summary, **header}


def _mimicnow(run, cmd, dataset, args, last):
    folder = Path(args["log_dir"])
    expected = [
        "--config",
        str(folder.parent / "recipe.yaml"),
        "--seed",
        str(args["seed"]),
        "--max-wall-seconds",
        str(BUDGET),
        "--run-dir",
        str(folder),
        "--cache-dir",
    ]
    config = yaml.safe_load((run / "recipe.yaml").read_text())
    taxonomy = Path(args["motion_dir"]) / "curricula/bones_seed_categories.json"
    if (
        len(cmd) != len(expected) + 3
        or Path(cmd[1]).name != "mimicnow_stream.py"
        or cmd[2:-1] != expected
        or not Path(cmd[-1]).is_absolute()
        or args["max_wall_seconds"] != BUDGET
        or config["checkpoint_seconds"] != list(range(30, BUDGET, 30))
        or config["adaptive_actor_taxonomy"] != str(taxonomy)
        or any(args.get(k) != v for k, v in config.items())
    ):
        raise ValueError("MimicNow command or configuration differs from the one-hour stream recipe")
    loaders = [
        json.loads(line)
        for line in (run / "train.log").read_text().splitlines()
        if line.startswith("{") and '"loader"' in line
    ]
    expected = {"loader": "mimicnow_stream", "frames": dataset.frames, "clips": dataset.clips}
    if (
        len(loaders) != 1
        or any(loaders[0].get(k) != v for k, v in expected.items())
        or not loaders[0]["peak_allocated_bytes"] > 0
    ):
        raise ValueError("MimicNow did not stream the expected library")
    timing = compare.read(run / "weights/timing.json")
    if (
        last["file"] != "final.pt"
        or Path(timing["checkpoint_path"]) != folder / "final.pt"
        or timing["seed"] != args["seed"]
        or timing["deadline_s"] != BUDGET
        or timing["deadline_met"] is not True
        or not 0 < timing["process_to_checkpoint_s"] <= last["seconds"]
        or type(timing["iteration"]) is not int
        or timing["iteration"] < 1
    ):
        raise ValueError("MimicNow timing differs from the last observed checkpoint")
    return timing["iteration"]


def _party(run, cmd, dataset, args, last):
    expected = [
        "--robot",
        "g1mj",
        "--seed",
        str(args["seed"]),
        "--log_dir",
        args["log_dir"],
        "--motion_dir",
        args["motion_dir"],
        "--stream-fp32",
        "--iterations",
        "1000000",
        "--ckpt_minutes",
        "0.5",
    ]
    loaders = re.findall(
        r"^(stream-fp32|compact-qd) frames=(\d+) peak_allocated_bytes=(\d+)$",
        (run / "train.log").read_text(),
        re.MULTILINE,
    )
    match = re.fullmatch(r"ckpt_(\d+)\.pt", last["file"])
    if (
        len(cmd) != len(expected) + 4
        or cmd[1] != "-u"
        or Path(cmd[2]).name != "party_train.py"
        or cmd[4:] != expected
        or args["robot"] != "g1mj"
        or args["iterations"] != 1000000
        or args["ckpt_minutes"] != 0.5
        or args.get("init")
        or args.get("resume")
        or len(loaders) != 1
        or loaders[0][:2] != ("stream-fp32", str(dataset.frames))
        or int(loaders[0][2]) <= 0
        or not match
        or int(match[1]) == 0
    ):
        raise ValueError("PartyMimic did not use the one-hour FP32 streaming recipe")
    return int(match[1])


def _archive(run, method, last):
    """Read only files involved in the comparison. The final weight was already hashed by ledger."""
    index = compare.read(run / "training-archive.json")
    name = f"weights/{last['file']}"
    if index.get("version") != 1 or index["files"].get(name) != {
        "sha256": last["sha256"],
        "bytes": (run / name).stat().st_size,
    }:
        raise ValueError("Last checkpoint differs from the private archive")
    paths = ["run.json", "checkpoints.json", "gpu.csv", "train.log", "weights/args.json"]
    if method == "mimicnow":
        paths.extend(["recipe.yaml", "weights/timing.json"])
    for name in paths:
        path = run / name
        if path.is_symlink() or index["files"].get(name) != {
            "bytes": path.stat().st_size,
            "sha256": data.sha(path),
        }:
            raise ValueError("Inputs differ from the private training archive")


def checkpoint(run, private):
    """Bind an eligible terminal export to its observer, training library, loader and GPU."""
    info = compare.read(run / "run.json")
    method, scope, seed = (info[k] for k in ("method", "scope", "seed"))
    dataset = for_scope(scope)
    inputs = study.study_inputs(info, build.TRAINING[scope], False)
    version = inputs["implementation"]
    gpu = [v.strip() for v in info["gpu"].split(",")]
    if (
        method not in LAYOUT
        or info["recipe"] != "study"
        or info["budget_s"] != BUDGET
        or info["commit"] != UPSTREAM[method]
        or seed not in build.SEEDS
        or inputs["training_reference"] != LAYOUT[method]
        or method == "mimicnow"
        and "full_loader_sha256" not in version
        or "external_adapter_sha256" in info
        or "observer_limit_s" in info
        or (run / "pilot.txt").exists()
        or len(gpu) != 3
        or not 78000 <= int(gpu[1]) <= 84000
        or not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", gpu[2])
    ):
        raise ValueError("Expected a completed, unranked one-hour streaming study on one H100")
    telemetry = study._telemetry(run, info)
    if telemetry["interval_s"] != 3 or telemetry["samples"] * 3 < BUDGET * 0.9:
        raise ValueError("Incomplete one-hour GPU sampling")
    last = diagnostics.ledger(run, BUDGET)[-1]
    _archive(run, method, last)
    started = execution.timestamp(info["started_utc"])
    finished = execution.timestamp(info["finished_utc"])
    # UTC timestamps have whole-second precision. The observer uses a monotonic clock.
    if finished <= started or finished - started + 1 < last["seconds"]:
        raise ValueError("Last checkpoint falls outside the recorded training interval")
    args = compare.read(run / "weights/args.json")
    if type(args["seed"]) is not int or args["seed"] != seed:
        raise ValueError("The resolved training seed differs from the command")
    check = _mimicnow if method == "mimicnow" else _party
    updates = check(run, info["command"], dataset, args, last)
    digest = verified_digest(run / "eval" / last["file"], last, info)
    # Paths identify the selected store and output, not hyperparameters. Compare
    # all remaining resolved trainer settings across seeds and both libraries.
    independent = {"log_dir", "seed", "motion_dir", "adaptive_actor_taxonomy"}
    settings = {k: v for k, v in args.items() if k not in independent}
    private[method, seed, scope] = _Control(run, gpu[2], (version, settings), started, finished)
    return (
        (method, "study", seed, scope),
        info["commit"],
        digest,
        {
            "updates": updates,
            "checkpoint_s": last["seconds"],
            "training_reference": LAYOUT[method],
            "checkpoint_sha256": last["sha256"],
            "policy_sha256": digest,
        },
    )


def paired(private):
    """Verify same physical card and initial cache without returning either identifier."""
    methods = {}
    verified = set()
    for method, seed in sorted({(m, s) for m, s, _ in private}):
        if not all((method, seed, scope) in private for scope in build.SCOPES):
            raise ValueError("Missing one side of the training pair")
        left, right = (private[method, seed, scope] for scope in build.SCOPES)
        if left.uuid != right.uuid:
            raise ValueError("Training pair used different physical GPUs")
        first, second = (left, right) if FIRST[method][seed - 1] == BONES.scope else (right, left)
        if first.finished > second.started:
            raise ValueError("Training intervals conflict with the predeclared crossover order")
        if left.setup != right.setup or methods.setdefault(method, left.setup) != left.setup:
            raise ValueError("Training implementation or recipe changed")
        if study_cache.check_pair(left.run, right.run, method) is not True:
            raise ValueError("Mismatched initial cache")
        verified.add((method, seed))
    return verified


def generate(manifest, store):
    private = {}

    def read_run(run, item):
        return checkpoint(run, private)

    motions, trials, identity = build.load_evidence(manifest, store, read_run)
    return report(motions, trials, identity, paired(private))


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
