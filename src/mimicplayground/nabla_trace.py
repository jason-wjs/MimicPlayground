"""Align native training logs and verified actor histories at a shard exchange."""

import math

from .catalog import BONES
from .compare import read
from .nabla_full import REVISION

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
CHANNELS = ("rew_mean", "critic_loss", "term_rate", "rew/action_rate")


def extrema(trace):
    return {
        key: fn(trace, key=lambda row: row[key])["iter"]
        for key, fn in zip(CHANNELS, (min, max, max, min), strict=True)
    }


def _finite(n):
    return type(n) in (int, float) and math.isfinite(n)


def _sample(row, index, prior):
    # The trainer refills its replay buffer every 2,000 updates, at 2.5 rows per update.
    if (
        type(row["iter"]) is not int
        or row["iter"] != index
        or type(row["replay_rows"]) is not int
        or row["replay_rows"] != min(1000, 1 + (index % 2000 + 1) * 5 // 2)
        or not all(_finite(row[k]) for k in METRICS)
        or row["wall_s"] <= prior
        or row["critic_loss"] < 0
        or row["grad_norm"] < 0
        or not 0 <= row["term_rate"] <= 1
        or not math.isclose(sum(row[k] for k in TERMS), row["rew_mean"], abs_tol=1e-4)
    ):
        raise ValueError("Invalid native training sample")


def index(paths):
    table = {}
    for path in paths:
        data = read(path)
        seed = data["seed"]
        if type(seed) is not int or seed < 0 or seed in table:
            raise ValueError("Expected a single native training trace per seed")
        table[seed] = data
    return table


def checked(data, history, run):
    """Check all snapshot bindings before reducing the trace to public numbers."""
    steps = range(UPDATES[0], UPDATES[-1] + 1, 10)
    event, snapshots, trace = data["exchange"], data["snapshots"], data["trace"]
    points = run["points"]
    if (
        history["scope"] != BONES.scope
        or history["implementation"]["commit"] != REVISION
        or data["seed"] != run["seed"]
        or data["timing_eligible"] is not False
        or data["action_rate_space"] != "setpoint"
        or len(trace) != len(steps)
        or len(snapshots) != len(UPDATES)
        or event["updates"] != 44000
        or not _finite(event["elapsed_s_approx"])
        or not points[2]["checkpoint_s"] < event["elapsed_s_approx"] < points[3]["checkpoint_s"] + 1
        or not _finite(event["prefetch_wait_s"])
        or event["prefetch_wait_s"] < 0
    ):
        raise ValueError("Incompatible trace or shard exchange")
    before = snapshots[0]["before"]
    _sample(before, steps.start - 10, 0)
    rows = {steps.start - 10: before}
    for i, row in zip(steps, trace, strict=True):
        _sample(row, i, rows[i - 10]["wall_s"])
        rows[i] = row
    if data["extrema_iterations"] != extrema(trace):
        raise ValueError("Native trace extrema differ from the samples")
    for i, point, snap in zip(UPDATES, points, snapshots, strict=True):
        if (
            snap["updates"] != i
            or snap["policy_sha256"] != point["policy_sha256"]
            or snap["trainer_s"] != point["trainer_s"]
            or snap["observer_s"] != point["checkpoint_s"]
            or not rows[i - 10]["wall_s"] < point["trainer_s"] < rows[i]["wall_s"]
            or snap["before"] != rows[i - 10]
            or snap["after"] != rows[i]
        ):
            raise ValueError("Training trace disagrees with the saved checkpoint")
    return {
        "exchange": event["updates"],
        "samples": [[t["iter"], *(t[k] for k in CHANNELS)] for t in trace],
    }
