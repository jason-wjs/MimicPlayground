"""Check the intervention and report within-seed changes on identical G1 replays."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from . import study_cache
from .compare import compare, improvements, read
from .data import CLIPS
from .evaluate import save
from .research import PROTOCOL


def _cache_environment(run, env):
    """Compare fixed-update settings across private copies of the compiler cache."""
    study_cache._checked(run / study_cache.RECORD, "xmimic")
    recorded = read(run / "environment.json")["variables"]
    device = recorded["CUDA_VISIBLE_DEVICES"]
    root = Path(recorded["XDG_CACHE_HOME"])
    if (
        not root.is_absolute()
        or ".." in root.parts
        or not isinstance(device, str)
        or not device.isdecimal()
        or env.get("CUDA_VISIBLE_DEVICES") != device
    ):
        raise ValueError("Unexpected research device or cache directory")
    # The device UUID is checked separately within every intervention pair.
    result = env.copy()
    del result["CUDA_VISIBLE_DEVICES"]
    for field in ("XLA_AUTOTUNE_CACHE_DIR", "XMIMIC_AOT_CACHE_DIR"):
        path = Path(env[field])
        if path.parent != root / "xmimic" or path.name == "..":
            raise ValueError("Unrecognized compiler cache directory")
        result[field] = path.relative_to(root).as_posix()
    flag = "--xla_gpu_per_fusion_autotune_cache_dir="
    flags = re.split(r"(\s+)", env["XLA_FLAGS"])
    key = "XLA_AUTOTUNE_CACHE_DIR"
    if [item for item in flags if item.startswith(flag)] != [flag + env[key]]:
        raise ValueError("XLA flags disagree with the recorded tuning cache")
    result["XLA_FLAGS"] = "".join(flag + result[key] if f.startswith(flag) else f for f in flags)
    return result


def evidence(path):
    run = path.parents[2]
    checkpoint = path.parent.name
    info = read(run / "run.json")
    if (
        path.parents[1].name != "eval"
        or info["status"] != "completed"
        or info["method"] != "xmimic"
        or info["scope"] != "bones129k"
        or info["protocol"] != PROTOCOL
    ):
        raise ValueError("Expected a completed full BONES XMimic research run")
    config = read(run / "weights/args.json")
    if any(config[k] != info[k] for k in ("seed", "iterations")):
        raise ValueError("Training configuration differs from the run manifest")
    records = [ck for ck in read(run / "checkpoints.json") if ck["file"] == checkpoint]
    export = read(path.parent / "export.json")
    replay = read(path / "summary.json")
    if (
        len(records) != 1
        or any(export[k] != records[0][k] for k in ("file", "sha256", "seconds"))
        or export["policy_sha256"] != replay["policy_sha256"]
        or any(replay[k] != info[k] for k in ("revision", "states", "fixture_sha256"))
    ):
        raise ValueError("Replay is not linked to the recorded checkpoint and data")
    update = int(checkpoint.removeprefix("ckpt_").removesuffix(".npz"))
    if not 0 < update <= config["iterations"]:
        raise ValueError("Checkpoint outside the training horizon")
    config.pop("log_dir")
    config.pop("bones_store")
    if "_env" in config and (run / study_cache.RECORD).is_file():
        config["_env"] = _cache_environment(run, config["_env"])
    return run, info, config, update


def motion_errors(path, profiles):
    """Retain only per-motion MPJPE after the full replay audit. Workers can publish out of order."""
    values = {name: np.full(CLIPS, np.nan) for name in profiles}
    observed = np.zeros(CLIPS, dtype=bool)
    with (path / "clips.jsonl").open() as f:
        for row in map(json.loads, f):
            i = row["id"]
            if not 0 <= i < CLIPS:
                raise ValueError("Motion ID outside BONES")
            observed[i] = True
            for name, errors in values.items():
                if not row[name]["failed"]:
                    errors[i] = row[name]["mpjpe_mm"]
    return values, hashlib.sha256(np.flatnonzero(observed).astype("<i8").tobytes()).hexdigest()


def motion_changes(baseline, candidate, profiles):
    """Report the distribution of paired changes and the extra error caused by perturbations."""
    (a, ids), (b, other) = (motion_errors(path, profiles) for path in (baseline, candidate))
    if ids != other:
        raise ValueError("Motion selection changed after replay audit")
    paired_nominal = np.isfinite(a["nominal"]) & np.isfinite(b["nominal"])
    for name, item in profiles.items():
        paired = np.isfinite(a[name]) & np.isfinite(b[name])
        delta = b[name][paired] - a[name][paired]
        if len(delta) != item["common_success"]:
            raise ValueError("MPJPE coverage differs from the replay audit")
        item["mpjpe_change_mm"] = (
            {
                "median": float(np.median(delta)),
                "p95": float(np.percentile(delta, 95)),
                "best": float(delta.min()),
                "worst": float(delta.max()),
                "improved": int((delta < 0).sum()),
                "worsened": int((delta > 0).sum()),
            }
            if len(delta)
            else {}
        )
        if name != "nominal":
            both = paired & paired_nominal
            penalty = {"common_success": int(both.sum())}
            if both.any():
                old, new = (float(np.mean(x[name][both] - x["nominal"][both])) for x in (a, b))
                penalty.update(baseline=old, candidate=new, delta=new - old)
            item["excess_mpjpe_mm"] = penalty
    return ids


def paired_trial(baseline, candidate):
    """Only one training flag may change, or compare two saves of a single training run."""
    lhs, a, old, before = evidence(baseline)
    rhs, b, new, after = evidence(candidate)
    if any(a[k] != b[k] for k in ("seed", "commit", "gpu")) or a.get("overrides", {}) != b.get(
        "overrides", {}
    ):
        raise ValueError("Different training seed, source, device or kernel settings")
    changed = {k for k in old.keys() | new.keys() if old.get(k) != new.get(k)}
    if lhs.resolve() == rhs.resolve() and before < after:
        intervention = {"updates": [before, after]}
    elif (
        before == after
        and set(old) == set(new)
        and len(changed) == 1
        and changed <= {"w_q_track", "delay_max_substeps", "practice_moments"}
    ):
        intervention = {k: [old[k], new[k]] for k in changed}
    else:
        raise ValueError("Expected a single controlled intervention at matched updates")
    trial = compare(baseline, candidate)
    trial["improvements"] = improvements(trial["profiles"], trial["count"])
    metrics = (
        "mpjpe_mm",
        "p95_mpjpe_mm",
        "end_effector_mm",
        "joint_mae_deg",
        "root_xy_cm",
        "target_rate_rad_s",
        "saturation",
        "foot_slide_cm_s",
    )
    trial["motion_set_sha256"] = motion_changes(baseline, candidate, trial["profiles"])
    for item in trial["profiles"].values():
        item["failed_delta"] = len(item["lost"]) - len(item["recovered"])
        means = item["paired"]
        item["delta"] = {
            k: means["candidate"][k] - means["baseline"][k]
            for k in metrics
            if means and means["candidate"].get(k) is not None and means["baseline"].get(k) is not None
        }
    return {"seed": a["seed"], "updates": [before, after], "change": intervention, **trial}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = paired_trial(args.baseline.resolve(), args.candidate.resolve())
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        save(args.out, result)
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
