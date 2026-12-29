"""Build the independent G1 transfer study for matched NablaMimic working-set schedules."""

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from benchmarks.scaling_g1_v1 import build
from mimicplayground import compare, data, full_nabla, nabla, nabla_full
from mimicplayground.catalog import BONES, FULL
from mimicplayground.evaluate import save
from mimicplayground.score import verified_policy

STUDY = "fast-rotation"
SCHEMA = "scaling-g1-nabla-fast-v1"
RECIPES = {BONES.scope: nabla_full.CONTROL, FULL.scope: nabla_full.RECIPE}
SCHEDULE = {
    "ws_shards": nabla_full.WIDTH,
    "ws_swap": nabla_full.PERIOD,
    "ckpt_every": nabla_full.PERIOD,
    "max_replay_rows_per_set": 1 + nabla_full.PERIOD * 5 // 2,
}
# Bind the observer and training adapter to the study revision even if the current tree changes.
STUDY_REVISION = "c8b7f89b7184812272759df36f3c9e6f3e40bdaf"
IMPLEMENTATION = {
    "adapter_sha256": "cbfeb540ce85c21a3fc97161759446f6317f63c916a7ee649965d10c28bc181b",
    "observer_sha256": "6cd6f03b5a753b2917af7b216f14dbca87fd1a1c207c76da108c280d01212daf",
    "execution_sha256": "b6bef0ca6cd9ca33f7f6e2ef01394cb8e54eb384dcb40331f0d124ae902d90cd",
    "nabla_full_sha256": "5561f4fa8feef90509ccb1c632cc72554e76b3aa9fd616edb51f500c43751b40",
    "nabla_adapter_sha256": "8ca5c7044565b8d032cb333be8205d0d18f998e625161e6e47658fb61ac68e32",
    "nabla_train_sha256": "5901a5c63646d41cd499ad8821e5171b56a68ade30e523d2d673fcd3fc3ebf6e",
}
COVERAGE = (
    "last_actor_clips_available",
    "last_actor_shards_available",
    "first_all_shards_save_s",
    "max_logged_replay_rows",
)


def validate_identity(info, variables):
    """Reject other clocks, probes, unrelated working sets and ordinary leaderboard trials."""
    scope = info["scope"]
    if (
        scope not in RECIPES
        or info["recipe"] != RECIPES[scope]
        or info["method"] != "nablamimic"
        or type(info["seed"]) is not int
        or info["seed"] not in build.SEEDS
        or info["commit"] != nabla_full.REVISION
        or info["status"] != "completed"
        or info["budget_s"] != nabla_full.BUDGET
        or info.get("timing_eligible") is not False
        or "external_adapter_sha256" in info
        or "H100" not in info["gpu"]
        or not 78000 <= int(info["gpu"].split(",")[1]) <= 84000
        or any(info[k] != v for k, v in build.TRAINING[scope].items())
        or any(info.get(k) != v for k, v in IMPLEMENTATION.items())
        or not re.fullmatch("[0-9a-f]{64}", info["nabla_cache_sha256"])
    ):
        raise ValueError("Expected a completed 1800-second fast-rotation study on the pinned training set")
    if (
        variables.get("XLA_PYTHON_CLIENT_ALLOCATOR") != "bfc"
        or variables.get("XLA_PYTHON_CLIENT_PREALLOCATE", "").lower() != "true"
        or float(variables.get("XLA_CLIENT_MEM_FRACTION", 0)) != 0.90
    ):
        raise ValueError("Expected the matched preallocated BFC pool")
    dataset = BONES if scope == BONES.scope else FULL
    shards = (dataset.clips + nabla.SHARD_SIZE - 1) // nabla.SHARD_SIZE
    handoff = (shards - 1) // nabla_full.WIDTH * nabla_full.PERIOD
    expected = SCHEDULE | {
        "clips": dataset.clips,
        "frames": dataset.frames,
        "shards": shards,
        "capacity_frames": 3044211 if dataset is BONES else 5518713,
        "first_all_shards_update": handoff,
        "first_save_after_all_shards_update": handoff + nabla_full.PERIOD,
    }
    if any(info["working_set_plan"][k] != v for k, v in expected.items()):
        raise ValueError("Mismatched working-set plan")


def checkpoint(run, probe, datasets):
    info = compare.read(run / "run.json")
    validate_identity(info, compare.read(run / "environment.json")["variables"])
    scope, seed = info["scope"], info["seed"]
    if (run / "pilot.txt").exists() or probe.resolve().is_relative_to(run.resolve()):
        raise ValueError("Supply a fresh study and a separate held-out probe directory")
    bindings = build.TRAINING[scope] | {"nabla_cache_sha256": info["nabla_cache_sha256"]}
    if datasets.setdefault(scope, bindings) != bindings:
        raise ValueError("The motion cache changed between study runs")

    # Recalculate exact handoffs, replay fill and every timed weight digest from the private run.
    stats = nabla_full.audit(run, seed, False, bones_control=scope == BONES.scope)
    if info["training_metrics"] != stats:
        raise ValueError("Fast-rotation training audit differs from its archive")
    record = compare.read(run / "checkpoints.json")[-1]
    policy = verified_policy(run / "eval" / record["file"], record)
    full_nabla.verify_probe(record, policy, probe)
    return (
        ("nablamimic", STUDY, seed, scope),
        info["commit"],
        data.sha(policy),
        {
            "training_recipe": info["recipe"],
            "updates": int(record["file"][5:-4]),
            "checkpoint_s": record["seconds"],
            **{k: stats[k] for k in COVERAGE},
        },
    )


def report(motions, trials, identity, datasets):
    """Allow completed seed pairs in order. Six-policy means require all three pairs."""
    seeds = sorted({key[2] for key in trials})
    expected = {
        ("nablamimic", STUDY, seed, scope, profile)
        for seed in seeds
        for scope in build.SCOPES
        for profile in build.PROFILES
    }
    if not seeds or seeds != list(build.SEEDS[: len(seeds)]) or trials.keys() != expected:
        raise ValueError("Supply both training sets and all profiles for consecutive seeds starting at 1")
    return {
        **build.summarize(motions, trials),
        **identity,
        "schema": SCHEMA,
        "study": STUDY,
        "study_revision": STUDY_REVISION,
        "timing_eligible": False,
        "training_sets": datasets,
        "budget_s": nabla_full.BUDGET,
        "working_set": SCHEDULE,
        "seeds": seeds,
        "complete": seeds == list(build.SEEDS),
        "profiles": list(build.PROFILES),
    }


def generate(manifest, store):
    datasets = {}

    def read_run(run, item):
        return checkpoint(run, manifest.parent / item["probe"], datasets)

    motions, trials, identity = build.load_evidence(manifest, store, read_run)
    return report(motions, trials, identity, datasets)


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
