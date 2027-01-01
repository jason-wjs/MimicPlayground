"""Replay with the scalar v1 controller, instrumenting the last force solve per 20 ms interval."""

import math

import mujoco as mj
import numpy as np

from .. import g1, sim
from ..controller import G1Controller
from .metrics import TRACE, termination
from .scenes import EDGE, EXIT, elevation

RADIUS = 0.005
# Bilinear interpolation between the two heel and two toe sphere centres on each foot.
SOLE = np.array(
    [[(1 - u) * (1 - v), (1 - u) * v, u * (1 - v), u * v] for u in np.linspace(0, 1, 5) for v in (0, 0.5, 1)]
)


def point_speed(model, d, body, point, normal):
    """Rigid-body point velocity relative to a static surface at the force evaluation.

    cvel and subtree_com still describe that evaluation even after qvel has integrated
    and Episode.step has updated body and geom transforms for pose errors.
    """
    wx, wy, wz, vx, vy, vz = d.cvel[body]
    x, y, z = point - d.subtree_com[model.body_rootid[body]]
    vx += wy * z - wz * y
    vy += wz * x - wx * z
    vz += wx * y - wy * x
    vn = vx * normal[0] + vy * normal[1] + vz * normal[2]
    return math.sqrt(max(0.0, vx * vx + vy * vy + vz * vz - vn * vn))


class Course:
    def __init__(self, model, scene):
        self.model, self.scene = model, scene
        self.ids = np.array([model.body(n).id for n in g1.TRACKED])
        self.feet = np.flatnonzero(
            np.isin(model.geom_bodyid, self.ids[[3, 6]]) & (model.geom_type == mj.mjtGeom.mjGEOM_SPHERE)
        )
        expected = np.array(
            [[-0.05, 0.025, -0.03], [-0.05, -0.025, -0.03], [0.12, 0.03, -0.03], [0.12, -0.03, -0.03]]
        )
        if (
            len(self.feet) != 8
            or not np.allclose(model.geom_size[self.feet, 0], RADIUS)
            or not np.allclose(model.geom_pos[self.feet], np.tile(expected, (2, 1)))
            or not np.array_equal(model.geom_bodyid[self.feet], np.repeat(self.ids[[3, 6]], 4))
            or not np.all(model.geom_friction[:, 0] == 1.0)
        ):
            raise ValueError("Expected the nominal G1 four-sphere feet and friction")
        self.slots = {int(g): divmod(i, 4) for i, g in enumerate(self.feet)}
        self.floor = model.geom("floor").id
        count = len(scene.boxes) + int(bool(scene.grid))
        if np.count_nonzero(model.geom_group == 5) != count:
            raise ValueError("Collision geometry does not match the terrain course")
        blocks = [model.geom(f"terrain-{i}").id for i in range(count)]
        self.obstacles = {blocks[i] for i in scene.interaction_blocks}
        self.landing = self.floor if scene.landing_block is None else blocks[scene.landing_block]
        self.ref = mj.MjData(model)

    def spawn(self, first, initial):
        """Check the actual p_init configuration on the approach without warm-starting a rollout."""
        d = self.ref
        mj.mj_resetData(self.model, d)
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = first[:3], sim.quat(first[3:12]), initial
        d.qpos[2] += self.scene.start_z
        mj.mj_forward(self.model, d)
        if d.warning.number.any():
            raise ValueError("Invalid initial terrain state")
        deep = [c for c in d.contact if c.dist < -1e-4]
        if any(0 in self.model.geom_bodyid[c.geom] for c in deep):
            return "penetration"
        if deep:
            return "self_penetration"
        centres = d.geom_xpos[self.feet]
        if centres[:, 0].max() + RADIUS >= EDGE:
            return "approach"
        levels = np.array([elevation(self.model, d, x, y) for x, y, _ in centres])
        if not np.allclose(levels, self.scene.start_z, atol=1e-6, rtol=0):
            return "approach"
        if (centres[:, 2] - RADIUS - levels).min() > 0.01:
            return "airborne"
        return None

    def contacts(self, d, row, feet_at_solve):
        m = self.model
        wrench = np.empty(6)
        for i, c in enumerate(d.contact):
            ga, gb = c.geom
            if m.geom_bodyid[ga] == 0:
                ground, other, normal = ga, gb, c.frame[:3]
            elif m.geom_bodyid[gb] == 0:
                ground, other, normal = gb, ga, -c.frame[:3]
            else:
                continue  # self-contact is not external support
            mj.mj_contactForce(m, d, i, wrench)
            f = float(wrench[0])
            if f <= 0:
                continue
            if other not in self.slots:
                row["body_force"] += f
                continue
            if normal[2] < 0.7:
                row["wall_force"] += f
                continue
            side, corner = self.slots[other]
            # c.pos bisects the contact gap. Project back to the surface on the ground body.
            point = c.pos - 0.5 * c.dist * normal
            x, z = point[0], point[2]
            if ground == self.floor:
                z = m.geom_pos[self.floor, 2]
            elif ground in self.obstacles:
                row["obstacle"][side] += f
            if ground == self.landing and x >= EXIT and abs(z - self.scene.end_z) <= 0.01:
                row["landing"][side] += f
            row["force"][side, corner] += f
            row["height"][side] += z * f
            row["slip"][side, corner] += f * point_speed(m, d, m.geom_bodyid[other], c.pos, normal)
        forces = row["force"]
        np.divide(row["slip"], forces, out=row["slip"], where=forces > 0)
        for side, load in enumerate(forces.sum(axis=1)):
            if load <= 0:
                continue
            row["height"][side] /= load
            points = SOLE @ feet_at_solve[side * 4 : (side + 1) * 4]
            gaps = row["gap"][side]
            if self.scene.family == "flat":
                gaps[:] = points[:, 2] - RADIUS - self.scene.start_z
            else:
                for j, (x, y, z) in enumerate(points):
                    gaps[j] = z - RADIUS - elevation(m, d, x, y)


def simulate(course, policy, clip):
    """One complete blind trial. Never translate policy reference z or share controller history."""
    clip_id, x, initial = clip
    model = course.model
    ep = sim.Episode(model, x, initial, clip_id, "nominal")
    d = ep.d
    support = course.scene.start_z
    d.qpos[2] += support
    controller = G1Controller(policy)
    a = np.zeros(len(x) - 1, dtype=TRACE)
    rot = np.empty((3, 3))
    for t, row in enumerate(a):
        mj.mju_quat2Mat(rot.ravel(), d.qpos[3:7])
        target = controller.step(
            q=d.qpos[7:], dq=d.qvel[6:], rotation=rot, omega=d.qvel[3:6], frames=ep.x[t : t + 11]
        )
        # Controller owns previous actions and residuals. Ignore v1's world-z stop and foot proxy.
        ep.step(t, model, course.ref, course.ids, course.feet, None, target)
        row["qpos"] = d.qpos
        row["ref"] = x[t + 1, [0, 1, 2, 11]]
        row["upright"] = ep.rot[t, 2, 2]
        course.contacts(d, row, ep.feet[t])
        support, stop = termination(row, support)
        if stop:
            break
    n = t + 1
    future = x[1 : n + 1]
    actual = (ep.pos[:n] - ep.pos[:n, :1]) @ g1.heading(ep.rot[:n])
    expected = (ep.ref[:n] - future[:, None, :3]) @ g1.heading(future[:, 3:12].reshape(n, 3, 3))
    a["error_mm"][:n] = 1000 * np.linalg.norm(actual - expected, axis=2)
    a["joint_deg"][:n] = np.degrees(np.abs(ep.q[:n] - future[:, 18:47]).mean(axis=1))
    return a[:n]
