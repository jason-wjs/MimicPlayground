"""Render the README figure from the two verified BONES comparison reports."""

import argparse
import math
from pathlib import Path
from statistics import median
from xml.etree import ElementTree as xml

from mimicplayground.catalog import BONES
from mimicplayground.compare import RULES
from mimicplayground.dashboard import load_group

SEEDS = RULES["formal_seeds"]
TITLES = {"official": "Official", "budget30": "Budget30"}
TRACKERS = {
    "xmimic": "XMimic",
    "mimicnow": "MimicNow",
    "partymimic": "PartyMimic",
    "nablamimic": "NablaMimic",
}
STYLE = """
svg{--paper:#fff;--ink:#152834;--note:#4e6270;--track:#e5edec;--time:#0c8068;--pose:#4163c5}
@media(prefers-color-scheme:dark){
svg{--paper:#152229;--ink:#edf3f1;--note:#b3c3ca;--track:#31464d;--time:#4fdfb6;--pose:#94aeff}
}
text{font-family:system-ui,sans-serif;fill:var(--ink);font-variant-numeric:tabular-nums}
.paper{fill:var(--paper)}.note{fill:var(--note)}.rule{fill:var(--track)}
.seconds{fill:var(--time)}.mpjpe_mm{fill:var(--pose)}
"""


def filename(mobile):
    return "bones-mobile.svg" if mobile else "bones.svg"


def summarize(rows):
    by_seed = {}
    for r in rows:
        s = r["seed"]
        if type(s) is not int or s not in SEEDS or s in by_seed:
            raise ValueError("Expected distinct formal seeds")
        by_seed[s] = r
    data = {"failed": [by_seed[s]["failed"] if s in by_seed else None for s in SEEDS]}
    if len(by_seed) == len(SEEDS):
        for key in ("seconds", "mpjpe_mm"):
            data[key] = median(r[key] for r in rows)
    return data


def _data(root):
    methods = set()
    panels = {}
    for recipe in TITLES:
        group = load_group(root / (recipe + "_g1_v1") / "comparison.json")
        if (group["scope"], group["recipe"], group["cohort"]) != (BONES.scope, recipe, "comparison"):
            raise ValueError("Use one formal BONES comparison per recipe")
        grouped = {}
        for row in group["fixed"]:
            grouped.setdefault(row["method"], []).append(row)
        panels[recipe] = {m: summarize(rows) for m, rows in grouped.items()}
        methods.update(grouped)
    order = sorted(methods, key=lambda m: (panels["official"].get(m, {}).get("seconds", math.inf), m))
    return panels, order


def _text(parent, x, y, value, size=17, *, end=False, bold=False, field=None, note=False):
    props = {"x": str(x), "y": str(y), "font-size": str(size)}
    if end:
        props["text-anchor"] = "end"
    if bold:
        props["font-weight"] = "650"
    if note:
        props["class"] = "note"
    if field:
        props["data-value"] = field
    xml.SubElement(parent, "text", props).text = value


def _rect(parent, x, y, w, h, color, **extra):
    props = {"x": str(x), "y": str(y), "width": str(w), "height": str(h), "class": color}
    xml.SubElement(parent, "rect", props | extra)


def _row(panel, y, method, data, limit, mobile):
    group = xml.SubElement(panel, "g", {"data-method": method})
    label = TRACKERS.get(method, method)
    xml.SubElement(group, "title").text = label
    _text(group, 18, y, label if len(label) <= 10 else label[:9] + "…", 16, bold=True)
    numbers = data["failed"]
    for i, value in enumerate(numbers):
        x = (262 + 64 * i) if mobile else (757 + 78 * i)
        _text(group, x, y, "—" if value is None else f"{value:,}", 16, end=True, field="failed")
    if "seconds" not in data:
        n = sum(v is not None for v in numbers)
        _text(
            group, 18 if mobile else 173, y + 28 if mobile else y, f"{n} of 3 seeds complete", 15, note=True
        )
        return
    for i, (key, scale) in enumerate((("seconds", RULES["budget_s"]), ("mpjpe_mm", limit))):
        x, span, right = (18 + 204 * i, 104, 193 + 204 * i) if mobile else (173 + 265 * i, 168, 416 + 255 * i)
        base = y + 28 if mobile else y
        value = data[key]
        _rect(group, x, base - 11, span, 9, "rule")
        _rect(
            group,
            x,
            base - 11,
            round(span * value / scale, 4),
            9,
            key,
            **{"data-value": key, "data-max": str(scale), "data-span": str(span)},
        )
        _text(group, right, base, f"{value:.2f}", 14 if mobile else 16, end=True, field=key)


def render(root, *, mobile=False):
    panels, methods = _data(root)
    largest = max(r.get("mpjpe_mm", 0) for p in panels.values() for r in p.values())
    limit = max(30, 5 * math.ceil(largest / 5))
    width, step = (416, 69) if mobile else (938, 41)
    y = 121 if mobile else 112
    height = y + len(panels) * (45 + len(methods) * step) + 36
    root = xml.Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "viewBox": f"0 0 {width} {height}",
            "width": str(width),
            "height": str(height),
            "role": "img",
            "aria-labelledby": "title desc",
        },
    )
    xml.SubElement(root, "title", id="title").text = "BONES-129K · G1 tracker results"
    xml.SubElement(root, "desc", id="desc").text = (
        "Median time to the final save and mean per-motion position error across three seeds. "
        "Failures are counts for seeds 1, 2 and 3 in order. Dashes indicate pending results."
    )
    xml.SubElement(root, "style").text = STYLE
    _rect(root, 0, 0, width, height, "paper")
    _text(root, 18, 36, "BONES-129K · G1 final checkpoints", 20 if mobile else 25, bold=True)
    info = "129,514 motions  ·  One H100  ·  CPU MuJoCo"
    _text(
        root,
        18 if mobile else width - 24,
        61 if mobile else 36,
        info,
        15 if mobile else 17,
        note=True,
        end=not mobile,
    )
    for x, key, name in [
        (18 if mobile else 173, "seconds", "Training time, s"),
        (222 if mobile else 438, "mpjpe_mm", "MPJPE, mm"),
    ]:
        _rect(root, x, y - 41, 11, 11, key)
        _text(root, x + 18, y - 30, name, 15, bold=True)
    if not mobile:
        _text(root, 18, y - 30, "Tracker", 15, bold=True)
        _text(root, 913, y - 30, "Failures by seed  ·  1 / 2 / 3", 15, end=True, bold=True)
    for recipe, panel in panels.items():
        group = xml.SubElement(root, "g", id=recipe)
        _rect(group, 18, y - 10, width - 36, 1, "rule")
        _text(group, 18, y + 16, TITLES[recipe], 19, bold=True)
        if mobile:
            _text(group, 390, y + 16, "Failures  ·  seeds 1 / 2 / 3", 14, end=True, note=True)
        y += 45
        for method in methods:
            _row(group, y, method, panel.get(method, summarize([])), limit, mobile)
            y += step
    _rect(root, 18, y - 12, width - 36, 1, "rule")
    _text(
        root,
        18,
        y + 15,
        f"Median of 3 seeds   ·   0–1,800 s   /   0–{limit} mm",
        14 if mobile else 15,
        note=True,
    )
    if not mobile:
        _text(root, width - 24, y + 15, "Nominal control   ·   50 Hz", 15, note=True, end=True)
    xml.indent(root)
    return xml.tostring(root, encoding="unicode") + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Benchmarks directory containing both formal reports")
    args = parser.parse_args()
    for mobile in (False, True):
        out = args.directory / filename(mobile)
        out.write_text(render(args.directory, mobile=mobile))
        print(out)


if __name__ == "__main__":
    main()
