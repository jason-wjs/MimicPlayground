"""Static G1 courses. Positions and distances are in metres in the route frame."""

import hashlib
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np

from .. import sim

EDGE = 0.85
TREAD = 0.32
EXIT = EDGE + 3 * TREAD
HALF_WIDTH = 1.2
DECK_END = 20.0
TERRAIN_GROUP = np.array([0, 0, 0, 0, 0, 1], np.uint8)
DOWN = np.array([0.0, 0.0, -1.0])


def digest(obj):
    raw = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class Box:
    pos: tuple[float, float, float]
    size: tuple[float, float, float]
    pitch: float = 0.0


def _deck(lo, hi, top):
    return Box(((lo + hi) / 2, 0, top / 2 - 0.05), ((hi - lo) / 2, HALF_WIDTH, top / 2 + 0.05))


@dataclass(frozen=True)
class Scene:
    family: str
    level: int
    start_z: float = 0.0
    end_z: float = 0.0
    boxes: tuple[Box, ...] = ()
    relief: float = 0.0
    grid: tuple[tuple[float, ...], ...] = ()

    @property
    def key(self):
        return "flat" if self.family == "flat" else f"{self.family}-{self.level}"

    @property
    def panel(self):
        return "probe" if self.family in ("rough", "boxes") else "core"

    @property
    def interaction_blocks(self):
        # A rounded sphere can touch the edge from either side. Use the actual
        # collider, never a projected X coordinate, to identify the tread.
        return {"flat": (), "up": (0, 1), "down": (1, 2), "boxes": (0, 1)}.get(self.family, (0,))

    @property
    def landing_block(self):
        return {"up": 2, "slope": 1, "platform": 0}.get(self.family)

    @property
    def spec(self):
        return dict(
            asdict(self),
            panel=self.panel,
            edge=EDGE,
            exit=EXIT,
            half_width=HALF_WIDTH,
            interaction_blocks=self.interaction_blocks,
            landing_block=self.landing_block,
        )

    @property
    def digest(self):
        return digest(self.spec)


def _courses():
    yield Scene("flat", 0)
    for level, degrees in enumerate((5, 12), 1):
        # Put the two *top* corners at EDGE and EXIT, not the centre line of the box.
        angle = math.radians(degrees)
        rise = (EXIT - EDGE) * math.tan(angle)
        thickness = 0.05
        ramp = Box(
            ((EDGE + EXIT) / 2 + thickness * math.sin(angle), 0, rise / 2 - thickness * math.cos(angle)),
            ((EXIT - EDGE) / (2 * math.cos(angle)), HALF_WIDTH, thickness),
            -angle,
        )
        yield Scene("slope", level, end_z=rise, boxes=(ramp, _deck(EXIT, DECK_END, rise)))
    x1, x2 = EDGE + TREAD, EDGE + 2 * TREAD
    for direction in ("up", "down"):
        for level, h in enumerate((0.04, 0.10), 1):
            if direction == "up":
                blocks = (_deck(EDGE, x1, h), _deck(x1, x2, 2 * h), _deck(x2, DECK_END, 3 * h))
                yield Scene(direction, level, end_z=3 * h, boxes=blocks)
            else:
                blocks = (_deck(-3.0, EDGE, 3 * h), _deck(EDGE, x1, 2 * h), _deck(x1, x2, h))
                yield Scene(direction, level, start_z=3 * h, boxes=blocks)
    for level, h in enumerate((0.075, 0.15), 1):
        yield Scene("platform", level, end_z=h, boxes=(_deck(EDGE, DECK_END, h),))
    # A fixed relief at 24 cm pitch. Ridges are wider than the 17 cm G1 foot.
    grid = np.random.default_rng(42).integers(1, 10, (11, 5)) / 10.0
    grid[:, [0, -1]] = 0
    grid[4, 2] = 1
    for level, h in enumerate((0.03, 0.07), 1):
        yield Scene("rough", level, relief=h, grid=tuple(map(tuple, grid.tolist())))
    for level, h in enumerate((0.04, 0.08), 1):
        yield Scene("boxes", level, boxes=(_deck(EDGE, x1, h), _deck(x2, EXIT, 1.5 * h)))


SCENES = {s.key: s for s in _courses()}


def _vec(values):
    return " ".join(map(str, values))


def build(xml, scene):
    """Compile once per course. Use the unmodified v1 actuator and floor builder."""
    if scene.family == "flat":
        return sim.build_model(xml)
    xml = Path(xml).resolve()
    tree = ET.parse(xml)
    world = tree.find("worldbody")
    if world.findall("geom") or tree.findall(".//geom[@group='5']"):
        raise ValueError("Expected the free-standing G1 model without static geometry or group 5")
    for i, box in enumerate(scene.boxes):
        ET.SubElement(
            world,
            "geom",
            name=f"terrain-{i}",
            group="5",
            type="box",
            pos=_vec(box.pos),
            size=_vec(box.size),
            euler=f"0 {box.pitch} 0",
        )
    if scene.grid:
        asset = tree.find("asset")
        ET.SubElement(
            asset,
            "hfield",
            name="relief",
            nrow=str(len(scene.grid)),
            ncol=str(len(scene.grid[0])),
            size=_vec(((EXIT - EDGE) / 2, HALF_WIDTH, scene.relief, 0.1)),
            elevation=_vec(v for row in scene.grid for v in row),
        )
        ET.SubElement(
            world,
            "geom",
            name="terrain-0",
            type="hfield",
            hfield="relief",
            group="5",
            pos=_vec(((EDGE + EXIT) / 2, 0, 0)),
        )
    # Leave the checkout read-only. The pinned G1 model resolves all STL paths under meshes/.
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "course.xml"
        (path.parent / "meshes").symlink_to(xml.parent / "meshes", target_is_directory=True)
        tree.write(path)
        return sim.build_model(path)


def elevation(model, data, x, y):
    """Intersect only terrain colliders. No hit means the infinite v1 floor."""
    distance = mj.mj_ray(model, data, np.array([x, y, 2.0]), DOWN, TERRAIN_GROUP, 1, -1, None)
    return max(0.0, 2.0 - distance) if distance >= 0 else 0.0


def align(x):
    """Rigidly rotate the whole motion onto +X without modifying the blind reference height."""
    dx, dy = x[-1, :2].astype(np.float64) - x[0, :2]
    length = math.hypot(dx, dy)
    if not math.isfinite(length) or length < 1e-6:
        raise ValueError("Undefined route direction")
    c, s = dx / length, dy / length
    rot = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    out = x.copy()
    out[:, :2] = (x[:, :2].astype(np.float64) - x[0, :2]) @ rot[:2, :2].T
    out[:, 3:12] = (rot @ x[:, 3:12].reshape(-1, 3, 3)).reshape(-1, 9)
    for start in (12, 15):
        out[:, start : start + 3] = x[:, start : start + 3] @ rot.T
    return out
