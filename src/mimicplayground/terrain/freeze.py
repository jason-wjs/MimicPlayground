"""Freeze motion-only selection and the compiled collision geometry before any policy replay."""

import json
import math
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import mujoco as mj
import numpy as np

from .. import controller, evaluate, g1, nabla, sim
from ..catalog import BONES
from ..compare import read
from ..data import library, sha
from ..shards import publication
from ..shared_cache import model_digest
from . import metrics, physics, scenes
from .metrics import RULES
from .physics import Course
from .scenes import SCENES, align, build, digest

PROTOCOL = "g1-terrain-blind-dev-v1"
COUNT = 256
HORIZON = 200
FILES = ("roster.jsonl", "motions.npy", "initial.npy")


def source_ids(name):
    """Conservative grouping proxy, not an assertion of performer or recording independence."""
    stem, _, actor = name.removesuffix("_M").rpartition("__")
    if not stem:
        stem, actor = actor, "unknown"
    return digest([re.sub(r"_\d+$", "", stem), actor]), digest(actor)


def candidate(x, initial, spawn):
    """First applicable reason wins. No policy or performance inputs are accepted."""
    if len(x) < 101:
        return "too_short", None
    if not np.isfinite(x).all():
        raise ValueError("Non-finite reference")
    length = math.dist(x[0, :2], x[-1, :2])
    if length < 2.5:
        return "low_displacement", None
    speed = length / ((len(x) - 1) * sim.DT)
    if speed > 2.2:
        return "fast", None
    if (
        x[:, 2].min() < 0.57
        or x[:, 2].max() > 1
        or x[:, 11].min() < 0.65
        or x[-RULES.finish_steps :, 11].min() < RULES.min_up
    ):
        return "posture", None
    route = align(x)
    forward = route[:, 0]
    if np.max(abs(route[:, 1])) > 0.40:
        return "curved", None
    if (np.maximum.accumulate(forward) - forward).max() > 0.15:
        return "reverse", None
    if np.quantile(route[:, 3], 0.1) < 0.60:
        return "non_forward", None
    if np.min(forward[-RULES.finish_steps :]) < RULES.goal_m + 0.05:
        return "late_arrival", None
    try:
        controller._rotations(route[:, 3:12].reshape(-1, 3, 3))
    except ValueError:
        return "invalid_rotation", None
    reason = spawn(route[0], initial)
    return (reason, None) if reason else ("eligible", speed)


def select(items):
    """One take per source proxy, equal speed quartiles, round-robin across actor suffixes."""
    unique = {}
    for row in sorted(items, key=lambda v: digest([PROTOCOL, 0, v["id"]])):
        unique.setdefault(row["source"], row)
    ranked = sorted(unique.values(), key=lambda v: (v["speed"], v["id"]))
    if len(ranked) < COUNT:
        raise ValueError("Insufficient distinct compatible motion groups")
    picked = []
    for q in range(4):
        block = ranked[q * len(ranked) // 4 : (q + 1) * len(ranked) // 4]
        used = Counter()
        order = []
        for row in sorted(block, key=lambda v: digest([PROTOCOL, q, v["id"]])):
            key = row["actor"]
            order.append((used[key], digest([q, key, row["steps"], row["id"]]), row))
            used[key] += 1
        picked.extend(dict(r, quartile=q) for _, _, r in sorted(order)[: COUNT // 4])
    return sorted(picked, key=lambda r: r["id"])


def _inventory(dest, meta, arr, bounds, flat):
    items = []
    reasons = Counter()
    with (dest / "roster.jsonl").open("w") as out:
        for i, lo, hi, initial in bounds:
            window = arr[lo : min(hi, lo + HORIZON + 1)]
            reason, speed = candidate(window, initial, flat.spawn)
            reasons[reason] += 1
            # Every source still owns an unmodified full-length flat v1 trial.
            record = {"id": i, "flat": [lo, hi], "terrain": reason}
            if reason == "eligible":
                group, actor = source_ids(meta["motions"][i]["name"])
                dx, dy = window[-1, :2].astype(float) - window[0, :2]
                record.update(
                    steps=len(window) - 1,
                    speed=speed,
                    source=group,
                    actor=actor,
                    origin=window[0, :2].tolist(),
                    yaw_rad=-math.atan2(dy, dx),
                )
                items.append(record)
            out.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
    return _coverage(items, reasons)


def _coverage(items, reasons):
    chosen = select(items)
    summary = {
        "source_clips": sum(reasons.values()),
        "flat_assigned": sum(reasons.values()),
        "reasons": dict(sorted(reasons.items())),
        "compatible_groups": len({r["source"] for r in items}),
        "selected_groups": len(chosen),
        "selected_actors": len({r["actor"] for r in chosen}),
        "speed_ranges_m_s": [
            [fn(r["speed"] for r in chosen if r["quartile"] == q) for fn in (min, max)] for q in range(4)
        ],
    }
    return chosen, summary


def _audit_roster(path, selected, coverage):
    """Re-derive the sample from every assignment, including exclusions and mirrors."""
    items = []
    reasons = Counter()
    offset = 0
    with path.open() as stream:
        for i, line in enumerate(stream):
            row = json.loads(line)
            lo, hi = row["flat"]
            if row["id"] != i or lo != offset or hi < lo + 2:
                raise ValueError("Incomplete full-length flat assignments")
            offset = hi
            reasons[row["terrain"]] += 1
            if row["terrain"] == "eligible":
                if row["steps"] != min(hi - lo - 1, HORIZON):
                    raise ValueError("Terrain window differs from the recording")
                items.append(row)
    if offset != BONES.frames or _coverage(items, reasons) != (selected, coverage):
        raise ValueError("BONES roster does not reproduce selection or coverage")


def _protocol():
    modules = (controller, g1, nabla, sim, physics, scenes, metrics)
    return {
        "protocol": PROTOCOL,
        "diagnostic_only": True,
        "rules": asdict(RULES),
        "sensor": "blind",
        "delay_steps": 0,
        "profile": "nominal",
        "batch": 1,
        "mujoco": mj.__version__,
        "numpy": np.__version__,
        "control_dt": sim.DT,
        "implementation": {m.__name__: sha(m.__file__) for m in modules} | {"freeze": sha(__file__)},
    }


def _courses(xml, chosen, frames, initial):
    result = {}
    for key, scene in SCENES.items():
        course = Course(build(xml, scene), scene)
        for row, x, q in zip(chosen, frames, initial, strict=True):
            issue = course.spawn(x[0], q)
            if issue:
                raise ValueError(f"Invalid spawn in {key}, motion {row['id']}: {issue}")
        result[key] = {
            "geometry": scene.spec,
            "geometry_sha256": scene.digest,
            "model_sha256": model_digest(course.model),
        }
    return result


def freeze(store, xml, out):
    identity, bounds = evaluate.selection(store, "full", False)
    if identity["scope"] != BONES.scope:
        raise ValueError("Requires the complete BONES store")
    meta, arr = library(store, verify=False)
    with publication(out, None, 1, 1) as (dest, _):
        dest.chmod(0o700)
        flat = SCENES["flat"]
        chosen, coverage = _inventory(dest, meta, arr, bounds, Course(build(xml, flat), flat))
        frames = np.zeros((COUNT, HORIZON + 1, 76), np.float32)
        initial = np.empty((COUNT, 29), np.float32)
        for j, r in enumerate(chosen):
            i = r["id"]
            _, lo, _, q = bounds[i]
            initial[j] = q
            n = r["steps"] + 1
            frames[j, :n] = align(arr[lo : lo + n])
        np.save(dest / "motions.npy", frames, allow_pickle=False)
        np.save(dest / "initial.npy", initial, allow_pickle=False)
        spec = {
            **_protocol(),
            "source": identity,
            "library_sha256": sha(store / "library.json"),
            "xml_sha256": sha(xml),
            "scenes": _courses(xml, chosen, frames, initial),
            "coverage": coverage,
            "selection": chosen,
            "selection_sha256": digest(chosen),
            "files": {name: sha(dest / name) for name in FILES},
        }
        evaluate.save(dest / "manifest.json", dict(spec, manifest_sha256=digest(spec)))
    return {
        "protocol": PROTOCOL,
        "manifest_sha256": digest(spec),
        "selection_sha256": digest(chosen),
        "coverage": coverage,
        "scenes": len(SCENES),
        "checked_spawns": len(SCENES) * COUNT,
    }


def load(root, xml=None):
    root = Path(root)
    spec = read(root / "manifest.json")
    tag = spec.pop("manifest_sha256")
    if (
        tag != digest(spec)
        or any(spec[k] != v for k, v in _protocol().items())
        or spec["files"] != {k: sha(root / k) for k in FILES}
        or xml is not None
        and sha(xml) != spec["xml_sha256"]
    ):
        raise ValueError("Terrain manifest, runtime or inputs changed")
    if list(spec["scenes"]) != list(SCENES) or any(
        digest(spec["scenes"][k]["geometry"]) != v.digest or spec["scenes"][k]["geometry_sha256"] != v.digest
        for k, v in SCENES.items()
    ):
        raise ValueError("Terrain geometry mismatch")
    selected = spec["selection"]
    coverage = spec["coverage"]
    if (
        spec["source"]["scope"] != BONES.scope
        or spec["source"]["init"] != "p_init"
        or coverage["flat_assigned"] != BONES.clips
        or coverage["source_clips"] != BONES.clips
        or sum(coverage["reasons"].values()) != BONES.clips
        or digest(selected) != spec["selection_sha256"]
        or len(selected) != COUNT
        or len({r["source"] for r in selected}) != COUNT
        or [r["id"] for r in selected] != sorted({r["id"] for r in selected})
        or Counter(r["quartile"] for r in selected) != {i: COUNT // 4 for i in range(4)}
        or any(not 0 <= r["id"] < BONES.clips or not 100 <= r["steps"] <= HORIZON for r in selected)
    ):
        raise ValueError("Invalid BONES terrain selection")
    _audit_roster(root / "roster.jsonl", selected, coverage)
    for name, shape in (("motions.npy", (COUNT, HORIZON + 1, 76)), ("initial.npy", (COUNT, 29))):
        array = np.load(root / name, allow_pickle=False, mmap_mode="r")
        if array.shape != shape or array.dtype != np.float32 or not np.isfinite(array).all():
            raise ValueError("Invalid frozen motion bundle")
    return dict(spec, manifest_sha256=tag)
