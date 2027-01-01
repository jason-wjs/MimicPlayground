"""Private, offline comparison of a terrain failure and the matched flat trial."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np

from ..g1 import TRACKED
from ..shared_cache import model_digest
from .metrics import RULES, termination
from .queue import label
from .replay import audit
from .scenes import SCENES, build, elevation


def html(template, payload):
    page = Path(__file__).with_name(f"{template}.html").read_text()
    data = json.dumps(payload, allow_nan=False, ensure_ascii=True, separators=(",", ":"))
    return page.replace("__MPLAY_JSON__", data.replace("<", "\\u003c"))


def choose(rows, scene, motion, reason=None):
    flat = {r["id"] for r in rows if r["scene"] == "flat" and r["passed"]}
    matching = [r for r in rows if r["scene"] == scene]
    if reason is not None:
        ids = [r["id"] for r in matching if r["reason"] == reason and motion in (None, r["id"])]
        if not ids:
            raise ValueError(f"No matching trial in {scene} with primary outcome {reason!r}")
        return next((i for i in ids if i in flat), ids[0])
    if motion is not None:
        if not any(r["id"] == motion for r in matching):
            raise ValueError("Unknown terrain motion")
        return motion
    failed = [r["id"] for r in matching if not r["passed"]]
    if not failed:
        raise ValueError("No failure on this course. Supply an explicit motion ID.")
    return next((i for i in failed if i in flat), failed[0])


def events(trace):
    """Jump to exact force and gate events before rounding display coordinates."""
    first = {}
    for name, mask in (
        ("First wall load", trace["wall_force"] >= RULES.load_n),
        ("First obstacle load", (trace["obstacle"] >= RULES.load_n).any(axis=1)),
        ("First body load", trace["body_force"] >= RULES.load_n),
        ("First gate crossing", trace["qpos"][:, 0] >= RULES.goal_m),
    ):
        if mask.any():
            first[name] = int(mask.argmax()) + 1
    first["Last frame"] = len(trace)
    return dict(sorted(first.items(), key=lambda item: item[1]))


def frames(model, scene, trace):
    ids = np.array([model.body(n).id for n in TRACKED])
    d = mj.MjData(model)
    data = []
    support = scene.start_z
    for row in trace:
        d.qpos[:] = row["qpos"]
        mj.mj_kinematics(model, d)
        force = row["force"].sum(axis=-1)
        support, _ = termination(row, support)
        load = force >= RULES.load_n
        data.append(
            {
                "joints": d.xpos[ids].round(5).tolist(),
                "ref": row["ref"][:3].round(5).tolist(),
                "force": force.round(2).tolist(),
                "height": [
                    round(float(z), 4) if m else None for m, z in zip(load, row["height"], strict=True)
                ],
                "slip": [
                    round(float(100 * (v @ f) / f.sum()), 2) if m else None
                    for m, v, f in zip(load, row["slip"], row["force"], strict=True)
                ],
                "coverage": [
                    round(float((abs(g) <= RULES.sole_gap_m).mean()), 3) if m else None
                    for m, g in zip(load, row["gap"], strict=True)
                ],
                "error": round(float(row["error_mm"].mean()), 1),
                "support": round(support, 4),
                "z_error": round(float(row["qpos"][2] - support - row["ref"][2]), 4),
                "up_error": round(float(row["upright"] - row["ref"][3]), 4),
                "body": round(float(row["body_force"]), 1),
                "wall": round(float(row["wall_force"]), 1),
                "interaction": bool((row["obstacle"] >= RULES.load_n).any()),
                "landing": bool((row["landing"] >= RULES.load_n).any()),
            }
        )
    return data


def inspect(bundle, spec, folder, scene, motion, xml, out, reason=None):
    if scene not in spec["scenes"]:
        raise ValueError(f"Unknown scene {scene!r}. Choose from {', '.join(spec['scenes'])}")
    summary, rows = audit(bundle, spec, folder)
    selected = choose(rows, scene, motion, reason)
    j = next(i for i, r in enumerate(spec["selection"]) if r["id"] == selected)
    raw = np.load(folder / "trace.npy", allow_pickle=False, mmap_mode="r")
    payload = {
        "id": selected,
        "policy": label(summary["inputs"]["policy"]),
        "scene": scene,
        "dt": spec["control_dt"],
        "rules": spec["rules"],
        "panes": {},
    }
    for key in dict.fromkeys(("flat", scene)):
        result = next(r for r in rows if r["scene"] == key and r["id"] == selected)
        model = build(xml, SCENES[key])
        if model_digest(model) != spec["scenes"][key]["model_sha256"]:
            raise ValueError("Viewer XML differs from the measured model")
        packet = raw[list(spec["scenes"]).index(key), j, : result["steps"]]
        data = frames(model, SCENES[key], packet)
        d = mj.MjData(model)
        mj.mj_forward(model, d)
        surface = [
            [round(float(x), 3), round(elevation(model, d, x, 0.0), 5)] for x in np.arange(0.80, 1.86, 0.005)
        ]
        payload["panes"][key] = {
            "result": result,
            "frames": data,
            "surface": surface,
            "events": events(packet),
        }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as f:
        out.chmod(0o600)
        f.write(html("inspect", payload))
    return {
        "private": True,
        "motion": selected,
        "scene": scene,
        "reason": payload["panes"][scene]["result"]["reason"],
    }
