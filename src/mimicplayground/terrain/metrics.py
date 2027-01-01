"""A terrain trial has separate survival, navigation, contact and tracking outcomes."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Rules:
    load_n: float = 20.0
    min_stance: int = 3
    sole_gap_m: float = 0.010
    sole_fraction: float = 0.80
    half_lane_m: float = 0.65
    goal_m: float = 2.05
    finish_fraction: float = 0.80
    finish_steps: int = 15
    min_up: float = 0.70
    max_path_rmse_m: float = 0.45
    fall_height_m: float = 0.25
    fall_tilt: float = 0.8


RULES = Rules()

# Little-endian packets keep the journal, offline scorer and private viewer in sync.
# ref = pelvis x, y, local z, Rzz. All force samples are from the last PD substep.
TRACE = np.dtype(
    [
        ("qpos", "<f8", 36),
        ("ref", "<f8", 4),
        ("upright", "<f8"),
        ("error_mm", "<f8", 14),
        ("joint_deg", "<f8"),
        ("force", "<f8", (2, 4)),  # support-facing normal force in N by foot sphere
        ("slip", "<f8", (2, 4)),  # contact point tangential speed in m/s
        ("height", "<f8", 2),  # force-weighted supporting surface height per foot
        ("gap", "<f4", (2, 15)),  # signed sole-to-surface gap at a 5 by 3 grid
        ("obstacle", "<f8", 2),
        ("landing", "<f8", 2),
        ("body_force", "<f8"),
        ("wall_force", "<f8"),
    ]
)


def termination(row, support):
    """Keep the last load-bearing height during flight. Never use the reference XY as ground."""
    loads = row["force"].sum(axis=1)
    loaded = loads >= RULES.load_n
    if loaded.any():
        support = float(loads[loaded] @ row["height"][loaded] / loads[loaded].sum())
    ref = row["ref"]
    stop = None
    if abs(row["qpos"][2] - support - ref[2]) > RULES.fall_height_m:
        stop = "height"
    elif abs(row["upright"] - ref[3]) > RULES.fall_tilt:
        stop = "tilt"
    return support, stop


def _contacts(a):
    force = a["force"]
    loads = force.sum(axis=2)
    loaded = loads >= RULES.load_n
    stances = supported = 0
    for side in (0, 1):
        edges = np.flatnonzero(np.diff(loaded[:, side], prepend=False, append=False))
        for lo, hi in edges.reshape(-1, 2):
            if hi - lo < RULES.min_stance:
                continue
            peak = lo + np.argmax(loads[lo:hi, side])
            gap = a["gap"][peak, side]
            stances += 1
            supported += int(np.mean(np.abs(gap) <= RULES.sole_gap_m) >= RULES.sole_fraction)
    weight = float(force[loaded].sum())
    return {
        "stances": stances,
        "supported": supported,
        "support_rate": supported / stances if stances else None,
        "loaded_foot_frames": int(loaded.sum()),
        "load_n_sum": weight,
        "slip_cm_s": float(100 * (force[loaded] * a["slip"][loaded]).sum() / weight) if weight else None,
        "wall_hit": bool((a["wall_force"] >= RULES.load_n).any()),
    }


def _held(force):
    """A single impact sample does not establish support on a tread or deck."""
    if len(force) < RULES.min_stance:
        return False
    loaded = force >= RULES.load_n
    windows = np.lib.stride_tricks.sliding_window_view(loaded, RULES.min_stance, axis=0)
    return bool(windows.all(axis=-1).any())


def score(a, scene, horizon):
    """Reconstruct the stop and every reported quantity from the retained packets alone."""
    if a.dtype != TRACE or a.ndim != 1 or not 0 < len(a) <= horizon:
        raise ValueError("Invalid terrain trace length or layout")
    if any(not np.isfinite(a[k]).all() for k in TRACE.names):
        raise ValueError("Non-finite terrain observation")
    if any((a[k] < 0).any() for k in ("force", "slip", "obstacle", "landing", "body_force", "wall_force")):
        raise ValueError("Negative load or slip")
    support = scene.start_z
    for i, row in enumerate(a):
        support, stop = termination(row, support)
        if stop and i < len(a) - 1:
            raise ValueError("Measurement continued after a terrain stop")
    if not stop and len(a) != horizon:
        raise ValueError("Trace length does not cover the reference")
    xy = a["qpos"][:, :2]
    x = xy[:, 0]
    ref = a["ref"]
    error = np.linalg.norm(xy - ref[:, :2], axis=1)
    path = float(np.sqrt(np.mean(error**2)))
    off_route = bool((np.abs(xy[:, 1]) > RULES.half_lane_m).any())
    touched = _held(a["obstacle"])
    crossed = bool((x >= RULES.goal_m).any())
    body = bool((a["body_force"] >= RULES.load_n).any())
    tail = slice(-RULES.finish_steps, None)
    stable = bool(
        not stop
        and len(a) >= RULES.finish_steps
        and (x[tail] >= RULES.goal_m).all()
        and (a["upright"][tail] >= RULES.min_up).all()
        and _held(a["landing"][tail])
    )
    if stop:
        reason = "fall_after_goal" if crossed else "fall_before_goal"
    elif body:
        reason = "body_contact"
    elif off_route:
        reason = "off_route"
    elif not crossed or x[-1] < RULES.finish_fraction * ref[-1, 0]:
        reason = "no_progress"
    elif scene.family != "flat" and not touched:
        reason = "no_interaction"
    elif not stable:
        reason = "unstable_finish"
    elif path > RULES.max_path_rmse_m:
        reason = "tracking"
    else:
        reason = "pass"
    return {
        "reason": reason,
        "passed": reason == "pass",
        "stop": stop,
        "steps": len(a),
        "survived": stop is None,
        "crossed": crossed,
        "stable": stable,
        "interacted": touched if scene.family != "flat" else None,
        "body_contact": body,
        "off_route": off_route,
        "end_x_m": float(x[-1]),
        "route_progress": max(0.0, min(1.0, float(x[-1]) / RULES.goal_m)),
        "path_rmse_m": path,
        "root_xy_cm": float(100 * error.mean()),
        "mpjpe_mm": float(a["error_mm"].mean()),
        "upper_mm": float(a["error_mm"][:, 7:].mean()),
        "lower_mm": float(a["error_mm"][:, 1:7].mean()),
        "joint_mae_deg": float(a["joint_deg"].mean()),
        **_contacts(a),
    }
