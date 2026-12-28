"""Check the intervention and report within-seed changes on identical G1 replays."""

import argparse
import json
from pathlib import Path

from .compare import compare, read
from .evaluate import save
from .research import PROTOCOL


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
    return run, info, config, update


def paired_trial(baseline, candidate):
    """Only one scalar training flag may change, or compare two saves of a single training run."""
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
        and changed <= {"w_q_track", "delay_max_substeps"}
    ):
        intervention = {k: [old[k], new[k]] for k in changed}
    else:
        raise ValueError("Expected a single controlled intervention at matched updates")
    trial = compare(baseline, candidate)
    metrics = (
        "mpjpe_mm",
        "joint_mae_deg",
        "root_xy_cm",
        "target_rate_rad_s",
        "saturation",
        "foot_slide_cm_s",
    )
    for item in trial["profiles"].values():
        item["failed_delta"] = len(item["lost"]) - len(item["recovered"])
        means = item["paired"]
        item["delta"] = {
            k: means["candidate"][k] - means["baseline"][k]
            for k in metrics
            if means and means["candidate"][k] is not None and means["baseline"][k] is not None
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
