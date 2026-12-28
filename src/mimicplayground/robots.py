"""Explicit joint and body maps for the Paired-304K research protocols.

The BONES benchmark keeps its original G1 model and control parameters.
The cross-robot track consumes independent robot specifications from S0.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from .data import sha
from .g1 import JOINTS


@dataclass(frozen=True, slots=True)
class Robot:
    alias: str
    name: str
    joints: tuple[str, ...]
    free_joint: str
    locked: tuple[str, ...]
    sparse5: tuple[str, ...]
    spec_sha256: str
    binding_sha256: str
    training_xml: str | None = None
    deployment_xml: str | None = None

    @property
    def protocol(self):
        return f"paired304k-{self.alias}-sparse5-v1"

    @property
    def closed_chain(self):
        return self.deployment_xml is not None

    def columns(self, names):
        """A free joint occupies seven qpos columns. Body joints occupy one each."""
        names = tuple(names)
        expected = {self.free_joint, *self.joints, *self.locked}
        if len(names) != len(expected) or names[0] != self.free_joint or set(names) != expected:
            raise ValueError(f"Unexpected or duplicate {self.alias} source joint")
        return (*range(7), *(6 + names.index(joint) for joint in self.joints))

    def project(self, qpos, names):
        if qpos.ndim != 2 or qpos.shape[1] != len(names) + 6:
            raise ValueError("Unexpected free-base state shape")
        return np.ascontiguousarray(qpos[:, self.columns(names)])

    def verify(self, assets):
        directory = Path(assets) / self.name
        path = directory / "robot.yaml"
        if sha(path) != self.spec_sha256:
            raise ValueError(f"Unexpected {self.alias} robot specification checksum")
        cfg = yaml.safe_load(path.read_text())
        if (
            cfg["name"] != self.name
            or tuple(cfg["joint_names"]) != self.joints
            or tuple(cfg["sparse5_bodies"]) != self.sparse5
            or tuple(cfg["foot_bodies"]) != self.sparse5[-2:]
        ):
            raise ValueError(f"Unexpected {self.alias} joint or body configuration")
        for key, digest in (("mjcf", self.training_xml), ("eval_mjcf", self.deployment_xml)):
            if digest and sha(directory / cfg[key]) != digest:
                raise ValueError(f"Unexpected {self.alias} {key} model checksum")
        if not self.training_xml and cfg["mjcf"] != "mjlab_g1":
            raise ValueError("Expected MJLab G1")
        return cfg

    def describe(self, assets=None):
        result = {
            "robot": self.name,
            "alias": self.alias,
            "protocol": self.protocol,
            "joints": self.joints,
            "locked": self.locked,
            "sparse5": self.sparse5,
            "closed_chain_eval": self.closed_chain,
            "spec_sha256": self.spec_sha256,
            "binding_sha256": self.binding_sha256,
            "mjcf_sha256": self.training_xml,
            "eval_mjcf_sha256": self.deployment_xml,
        }
        if assets is not None:
            cfg = self.verify(assets)
            result.update(spec_verified=True, height_m=cfg["morphology"]["height_m"])
        return result


_g1 = tuple(JOINTS)
_h2 = tuple(
    j.replace("ankle_roll", "ankle_pitch") if "ankle_roll" in j else j.replace("ankle_pitch", "ankle_roll")
    for j in JOINTS
)
_a3 = (*_g1[12:], *_g1[:12])
_g1_points = (
    "pelvis",
    "torso_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
)
ROBOTS = (
    Robot(
        "g1",
        "unitree_g1",
        _g1,
        "floating_base_joint",
        (),
        _g1_points,
        "e6c6b678396f8a3de9516ed2207875f66eec369dcc2b4ca5ea3a73fbd34a6c41",
        "b3fe481e20d6ff5e8c346ad726dfe227aa6e34d37f137eec2e5f13cb933fcf4f",
    ),
    Robot(
        "h2",
        "unitree_h2",
        _h2,
        "floating_base_joint",
        ("head_pitch_joint", "head_yaw_joint"),
        tuple(n.replace("ankle_roll", "ankle_pitch") for n in _g1_points),
        "11959dcf556c75751eb0aaf5d9d79aac42a922dd84ec903b4a3c3fd7a1741671",
        "796069628830a9de2d930c09c709d28d1e33aec19cedab71678c4b4499d9c43c",
        "911f78b1e399b6030ac6273279c6302f96ac4144fd3c1edc30d5adcd3b91c119",
    ),
    Robot(
        "a3",
        "agibot_a3",
        _a3,
        "free_joint",
        ("head_yaw_joint", "ultra_head_pitch_joint"),
        ("pelvis_link", *(n.replace("_link", "_Link") for n in _g1_points[1:])),
        "dbe1e12e8baa942fc39fd334776539b15dcaccfb3bc911bb27f77763c61f8b63",
        "2d547a5f7189de7b244783d94ef4da96df7ea7eaff1c3dc5481e7062f62bb601",
        "8cb56c18d8b6f659e264d44968082ea5c6d1381114c9f82172250735f79209b8",
        "b453650f14c2df608a2e9f51367cab50e88c57dc4b49101f7696f300c9ade8cc",
    ),
)


def robot(name):
    for r in ROBOTS:
        if name in (r.name, r.alias):
            return r
    raise ValueError(f"Unknown robot {name}")
