"""G1 29-DoF SDK order and BeyondMimic-style motor parameters."""

import numpy as np

LEGS = ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"]
ARMS = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
SIDES = ("left", "right")
JOINTS = (
    [f"{side}_{j}_joint" for side in SIDES for j in LEGS]
    + [f"waist_{j}_joint" for j in ("yaw", "roll", "pitch")]
    + [f"{side}_{j}_joint" for side in SIDES for j in ARMS]
)
TRACKED = [
    "pelvis",
    *[f"{s}_{b}_link" for s in SIDES for b in ("hip_roll", "knee", "ankle_roll")],
    "torso_link",
    *[f"{s}_{b}_link" for s in SIDES for b in ("shoulder_roll", "elbow", "wrist_yaw")],
]
Q0 = np.array(
    [-0.312, 0, 0, 0.669, -0.363, 0] * 2
    + [0] * 3
    + [0.2, 0.2, 0, 0.6, 0, 0, 0]
    + [0.2, -0.2, 0, 0.6, 0, 0, 0]
)
SMALL, MEDIUM, LARGE, WRIST = 0.003609725, 0.010177520, 0.025101925, 0.00425
ARMATURE = np.array(
    [MEDIUM, LARGE, MEDIUM, LARGE, 2 * SMALL, 2 * SMALL] * 2
    + [MEDIUM, 2 * SMALL, 2 * SMALL]
    + ([SMALL] * 5 + [WRIST] * 2) * 2
)
LIMIT = np.array([88, 139, 88, 139, 50, 50] * 2 + [88, 50, 50] + ([25] * 5 + [5] * 2) * 2)
KP = ARMATURE * (20 * np.pi) ** 2
KD = 4 * ARMATURE * 20 * np.pi
SCALE = 0.25 * LIMIT / KP


def heading(r):
    x, y = r[..., 0, 0], r[..., 1, 0]
    length = np.sqrt(x * x + y * y + 1e-9)
    c, s = x / length, y / length
    out = np.zeros_like(r)
    out[..., 0, 0] = out[..., 1, 1] = c
    out[..., 0, 1], out[..., 1, 0], out[..., 2, 2] = -s, s, 1
    return out


def goal(frames):
    """Ten future goals in the reference heading frame, one 11-frame window per row."""
    frames = frames.reshape(-1, 11, 76)
    future = frames[:, 1:]
    rot = future[:, :, 3:12].reshape(-1, 10, 3, 3)
    yaw = heading(frames[:, 0, 3:12].reshape(-1, 3, 3))
    return np.concatenate(
        (
            (future[:, :, :3] - frames[:, :1, :3]) @ yaw,
            (yaw[:, None].swapaxes(-1, -2) @ rot)[..., :2].reshape(-1, 10, 6),
            np.einsum("bti,btij->btj", future[:, :, 12:15], rot),
            np.einsum("bti,btij->btj", future[:, :, 15:18], rot),
            future[:, :, 18:47],
            future[:, :, 47:] * 0.1,
        ),
        axis=2,
        dtype=np.float32,
    ).reshape(-1, 730)
