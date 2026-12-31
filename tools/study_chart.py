"""Render the CPU portion of the five-tracker study for the README."""

import argparse
import csv
import math
from itertools import product
from pathlib import Path
from statistics import median
from xml.etree import ElementTree as xml

from mimicplayground.catalog import BONES
from mimicplayground.sim import PROFILES
from tools.readme_chart import SEEDS, STYLE, _rect, _text
from tools.replay_study import KEY, METHODS, index

FIELDS = (
    ("failed", "Failures", (0, 10, 100, 1000, 4000), math.log1p, ",.0f"),
    ("common_mpjpe_mm", "MPJPE (mm)", (0, 10, 20, 30), float, ".2f"),
)
CONDITIONS = (("nominal", "Nominal", "seconds"), ("delay20", "20 ms delay", "mpjpe_mm"))


def render(root, *, mobile=False):
    with (root / "flashmimic_g1_v1/cpu_budget30.csv").open() as file:
        table = index(list(csv.DictReader(file)), KEY, product(METHODS, map(str, SEEDS), PROFILES))
    (common,) = {int(r["common_success"]) for r in table.values()}
    width, height = (416, 570) if mobile else (938, 304)
    svg = xml.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        viewBox=f"0 0 {width} {height}",
        width=str(width),
        height=str(height),
        role="img",
        **{"aria-labelledby": "title desc"},
    )
    title = "What changes with 20 ms of delay?"
    xml.SubElement(svg, "title", id="title").text = title
    xml.SubElement(svg, "desc", id="desc").text = (
        f"CPU MuJoCo at 30 minutes. Three-seed medians of failures over all {BONES.clips:,} motions "
        f"and local pose error in millimeters on {common:,} shared successes. Lower is better."
    )
    xml.SubElement(svg, "style").text = STYLE
    _rect(svg, 0, 0, width, height, "paper")
    _text(svg, 18, 32, title, 19 if mobile else 24, bold=True)
    for i, (_, name, color) in enumerate(CONDITIONS):
        x, y = (18 + 124 * i, 56) if mobile else (665 + 122 * i, 32)
        _rect(svg, x, y - 10, 12, 8, color)
        _text(svg, x + 19, y, name, 15)
    for column, (field, label, ticks, scale, fmt) in enumerate(FIELDS):
        y = 89 + 221 * column if mobile else 71
        x = 133 if mobile else 162 + 400 * column
        span = 141 if mobile else 219
        right = width - 18 if mobile else x + 356
        subtitle = f"all {BONES.clips:,} motions" if not column else f"{common:,} shared successes"
        panel = xml.SubElement(svg, "g", id=field)
        _text(panel, 18 if mobile else x, y, f"{label}  ·  {subtitle}", 15 if mobile else 16, bold=True)
        for tick in ticks:
            mark = round(x + span * scale(tick) / scale(ticks[-1]), 2)
            _rect(panel, mark, y + 13, 1, 158, "rule")
            _text(
                panel,
                mark + 4,
                y + 188,
                str(tick) if tick < 1000 else f"{tick // 1000}k",
                13,
                end=True,
                note=True,
            )
        for n, (method, name) in enumerate(METHODS.items()):
            base = y + 28 + 32 * n
            row = xml.SubElement(panel, "g", {"data-method": method})
            if mobile or not column:
                _text(row, 18, base + 5, name, 15 if mobile else 16, bold=True)
            for i, (condition, _, color) in enumerate(CONDITIONS):
                value = median(float(table[method, str(s), condition][field]) for s in SEEDS)
                if not 0 <= value <= ticks[-1]:
                    raise ValueError(f"Out of range: {method} {condition} {field}")
                length = round(span * scale(value) / scale(ticks[-1]), 2)
                _rect(row, x, base - 7 + i * 9, length, 5, color)
                _text(
                    row,
                    right - (1 - i) * (59 if mobile else 66),
                    base + 5,
                    format(value, fmt),
                    14 if mobile else 16,
                    end=True,
                    field=condition,
                )
                row[-1].set("class", color)
    _text(
        svg,
        18,
        height - (34 if mobile else 15),
        "CPU MuJoCo  ·  30 min  ·  Medians of 3 seeds",
        14,
        note=True,
    )
    _text(
        svg,
        18 if mobile else width - 18,
        height - 15,
        "Log scale for failures + 1   ·   Linear scale for mm",
        14,
        note=True,
        end=not mobile,
    )
    xml.indent(svg)
    return xml.tostring(svg, encoding="unicode") + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    for mobile in (False, True):
        filename = "delay-mobile.svg" if mobile else "delay.svg"
        (root / "flashmimic_g1_v1" / filename).write_text(render(root, mobile=mobile))
