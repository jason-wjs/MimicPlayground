"""Summarize the matched 43,000–44,500 native update interval without private motion data."""

import argparse
import json
import math
from datetime import datetime
from itertools import islice
from pathlib import Path

from nabla_native import REVISION
from nabla_window import verify

from mimicplayground.catalog import BONES
from mimicplayground.compare import read

UPDATES = (43000, 43500, 43750, 44000, 44500)
TERMS = (
    "rew/body_pos",
    "rew/body_ori",
    "rew/body_lin_vel",
    "rew/body_ang_vel",
    "rew/root_pos",
    "rew/root_ori",
    "rew/action_rate",
    "rew/joint_limit",
    "rew/term_pen",
)
METRICS = ("wall_s", "actor_loss", "critic_loss", "grad_norm", "term_rate", "rew_mean", *TERMS)


def samples(path):
    """The log is zero-based and follows an update. Save n precedes log row n."""
    rows = {}
    with path.open() as stream:
        for line in stream:
            r = json.loads(line)
            i = r["iter"]
            if i < UPDATES[0] - 10:
                continue
            expected = UPDATES[0] - 10 + 10 * len(rows)
            if (
                i != expected
                or r["env_steps"] != (i + 1) * 4096 * 64
                or r["replay_fill"] != 4096 * min(1000, 1 + (i % 2000 + 1) * 5 // 2)
                or not all(math.isfinite(r[k]) for k in METRICS)
                or not math.isclose(sum(r[k] for k in TERMS), r["rew_mean"], abs_tol=1e-4)
                or any(
                    r["engine_diag"][k]
                    for k in ("nonfinite_rows", "nonfinite_cotangent_rows", "replay_mismatch_worlds")
                )
            ):
                raise ValueError(f"Inconsistent native log at iteration {i}")
            rows[i] = {"iter": i, "replay_rows": r["replay_fill"] // 4096, **{k: r[k] for k in METRICS}}
            if i == UPDATES[-1]:
                break
    if UPDATES[-1] not in rows:
        raise ValueError("Wait for the complete native log interval")
    return rows


def report(run, windows):
    info = read(run / "run.json")
    weights = run / "weights"
    cfg = read(weights / "config.json")
    if (
        info["scope"] != BONES.scope
        or info["commit"] != REVISION
        or cfg["seed"] != info["seed"]
        or cfg["action_rate_space"] != "setpoint"
        or cfg["ws_swap"] != 2000
        or cfg["ws_shards"] != 8
        or cfg["ckpt_every"] != 250
    ):
        raise ValueError("Expected the pinned BONES native schedule and setpoint reward")
    rows = samples(weights / "log.jsonl")
    snapshots = []
    for update in UPDATES:
        folder = windows / f"update-{update}"
        entry = verify(run, folder)
        window = read(folder / "window.json")
        before, after = rows[update - 10], rows[update]
        if (
            window["clock"] != "updates"
            or entry["updates"] != update
            or not before["wall_s"] < entry["trainer_s"] < after["wall_s"]
        ):
            raise ValueError("Frozen update does not match training logs")
        snapshots.append(
            {
                "updates": update,
                "observer_s": entry["observer_s"],
                "trainer_s": entry["trainer_s"],
                "policy_sha256": window["files"]["policy.onnx"],
                "before": before,
                "after": after,
            }
        )
    with (weights / "working_sets.jsonl").open() as stream:
        swap = json.loads(next(islice(stream, 44000 // 2000, None)))
    loaded = swap["loaded_utc"] - datetime.fromisoformat(info["started_utc"]).timestamp()
    if not snapshots[2]["observer_s"] < loaded < snapshots[3]["observer_s"] + 1:
        raise ValueError("Exchange time outside the matched save interval")
    trace = [rows[i] for i in range(UPDATES[0], UPDATES[-1] + 1, 10)]
    extrema = {
        key: fn(trace, key=lambda r: r[key])["iter"]
        for key, fn in (("critic_loss", max), ("rew_mean", min), ("rew/action_rate", min), ("term_rate", max))
    }
    return {
        "seed": info["seed"],
        "timing_eligible": False,
        "action_rate_space": cfg["action_rate_space"],
        "exchange": {"updates": 44000, "elapsed_s_approx": loaded, "prefetch_wait_s": swap["wait_s"]},
        "extrema_iterations": extrema,
        "snapshots": snapshots,
        "trace": trace,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--windows", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(report(args.run, args.windows), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
