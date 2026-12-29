"""Publish anonymous development aggregates from repeated XMimic runs and their private evidence."""

import argparse
import hashlib
import json
from functools import cache
from pathlib import Path

import numpy as np

from . import study_cache
from .compare import read
from .data import sha
from .evaluate import save, selection
from .research import VARIANTS, command
from .research_cohort import paired_cohort
from .research_pair import evidence
from .research_view import CONTRASTS, HEADER, rows
from .score import verified_policy
from .sim import Policy
from .study import PUBLIC

BASE = {"w_q_track": 0.0, "practice_moments": "0:0.3,850:0.2", "delay_max_substeps": 0}


def _point(path, identity, common, lengths, *, device_per_seed=False):
    run, info, cfg, update = evidence(path)
    replay = read(path / "summary.json")
    variant = info["recipe"].removeprefix("research-")
    if (
        info["recipe"] != f"research-{variant}"
        or variant not in VARIANTS
        or any(replay.get(k) != v for k, v in identity.items())
    ):
        raise ValueError("Unexpected training variant or development selection")
    with (path / "clips.jsonl").open() as stream:
        for row in map(json.loads, stream):
            expected = lengths.get(row.pop("id"))
            if expected is None or any(
                m["steps"] > expected or (not m["failed"] and m["steps"] != expected) for m in row.values()
            ):
                raise ValueError("Replay length differs from the development fixture")
    training = read(run / "weights/args.json")
    cmd, env = command(
        info["command"][0],
        training["bones_store"],
        Path(training["log_dir"]).parent,
        variant,
        info["seed"],
        info["iterations"],
        cfg["ckpt_every"],
    )
    if cmd != info["command"] or info["overrides"] != env:
        raise ValueError("Training invocation differs from the research variant")
    settings = BASE.copy()
    for flag, value in zip(VARIANTS[variant][::2], VARIANTS[variant][1::2], strict=True):
        key = flag.removeprefix("--")
        settings[key] = type(cfg[key])(value)
    if any(cfg[k] != v for k, v in settings.items()):
        raise ValueError("Training settings differ from the research variant")
    training_keys = ("commit", "monitor_sha256", "iterations")
    if not device_per_seed:
        training_keys += ("gpu",)
    for source, keys in (
        (info, training_keys),
        (replay, ("xml_sha256", "mujoco", "ort")),
    ):
        if any(common.setdefault(k, source[k]) != source[k] for k in keys):
            raise ValueError("Different runtime, trainer or training budget in one study")
    record = read(path.parent / "export.json")
    if sha(run / "weights" / record["file"]) != record["sha256"]:
        raise ValueError("Research checkpoint digest differs from the recorded export")
    policy = verified_policy(path.parent, record, info)
    if record["check_sha256"] != replay["check_sha256"]:
        raise ValueError("Parity fixture differs from the replay")
    parity = Policy(policy).parity
    compile_s = read(run / "weights/compile.json")["compile_s"]
    if not (info["stats"]["reported_compile_s"] == compile_s < record["seconds"]):
        raise ValueError("Inconsistent timing evidence")
    seed = cfg.pop("seed")
    normalized = json.dumps(cfg, sort_keys=True, allow_nan=False).encode()
    cache_path = run / study_cache.RECORD
    cache = (
        {"cache_sha256": study_cache._checked(cache_path, "xmimic")["sha256"]} if cache_path.is_file() else {}
    )
    return seed, {
        **cache,
        "variant": variant,
        "update": update,
        "configuration_sha256": hashlib.sha256(normalized).hexdigest(),
        "adapter_sha256": info["adapter_sha256"],
        "checkpoint_sha256": record["sha256"],
        "checkpoint_s": record["seconds"],
        "compile_s": compile_s,
        "policy_sha256": record["policy_sha256"],
        "check_sha256": record["check_sha256"],
        "onnx_max_abs_error": parity,
    }


def _aggregate(stats):
    changes = stats["mpjpe_change_mm"]
    aggregate = {
        "common_success": stats["common_success"],
        **{key: len(stats[key]) for key in ("lost", "recovered", "common_failed")},
        "paired": {side: {k: row[k] for k in PUBLIC if k in row} for side, row in stats["paired"].items()},
        "mpjpe_change_mm": {k: changes[k] for k in ("median", "improved", "worsened") if k in changes},
    }
    if "excess_mpjpe_mm" in stats:
        aggregate["excess_mpjpe_mm"] = stats["excess_mpjpe_mm"]
    return aggregate


def publish(store, runs, updates, *, device_per_seed=False):
    """Rebuild every paired result before discarding paths, raw motion IDs and device identity."""
    if not updates or not runs:
        raise ValueError("Specify run pairs and checkpoint updates")
    identity, targets = selection(store, "dev", False)
    lengths = {i: end - start - 1 for i, start, end, _ in targets}
    ids = np.array(sorted(lengths), dtype="<i8")
    expected = hashlib.sha256(ids.tobytes()).hexdigest()
    common, pairs = {}, []
    point = cache(lambda path: _point(path, identity, common, lengths, device_per_seed=device_per_seed))
    for before, after in updates:
        paths = [
            (a / "eval" / f"ckpt_{before:06d}.npz/dev", b / "eval" / f"ckpt_{after:06d}.npz/dev")
            for a, b in runs
        ]
        cohort = paired_cohort(paths, device_per_seed=device_per_seed)
        if device_per_seed:
            match = cohort["device_matching"]
            if common.setdefault("device_matching", match) != match:
                raise ValueError("Different device allocation across updates")
        checkpoints = {}
        for a, b in paths:
            seed, baseline = point(a)
            _, candidate = point(b)
            checkpoints[seed] = (baseline, candidate)
        for trial in cohort["trials"]:
            if trial["motion_set_sha256"] != expected:
                raise ValueError("Actual motion IDs differ from the development fixture")
            left, right = checkpoints[trial["seed"]]
            pairs.append(
                {
                    "seed": trial["seed"],
                    "baseline": left,
                    "candidate": right,
                    "profiles": {k: _aggregate(v) for k, v in trial["profiles"].items()},
                }
            )
    first = pairs[0]
    variants = first["baseline"]["variant"], first["candidate"]["variant"]
    contrast = next((k for k, v in CONTRASTS.items() if v == variants), "training_duration")
    common.pop("gpu", None)
    result = {
        **HEADER,
        **common,
        "revision": identity["revision"],
        "states_sha256": identity["states"],
        "fixture_sha256": identity["fixture_sha256"],
        "ids_sha256": identity["ids_sha256"],
        "contrast": contrast,
        "pairs": pairs,
    }
    rows(result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--pair", type=Path, nargs=2, action="append", required=True, metavar=("BASE", "NEW"))
    p.add_argument(
        "--updates", type=int, nargs=2, action="append", required=True, metavar=("BEFORE", "AFTER")
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device-per-seed", action="store_true", help="Match physical H100s within each seed")
    args = p.parse_args()
    result = publish(args.store, args.pair, args.updates, device_per_seed=args.device_per_seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, result)


if __name__ == "__main__":
    main()
