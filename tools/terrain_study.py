"""Connect the blind terrain experiment to the published BONES policy identities."""

import argparse
import csv
import math
from itertools import product
from pathlib import Path
from statistics import median
from xml.etree import ElementTree as xml

from mimicplayground.compare import read
from mimicplayground.terrain import release, report
from tools.readme_chart import SEEDS, STYLE, _rect, _text
from tools.replay_study import FLASH, index
from tools.replay_study import METHODS as LABELS

METHODS = report.METHODS
CUTS = (600, 1200, 1800)
RUN = ("method", "seed")


def match(root, panels):
    """Join digests and save times only. No GPU replay score enters the terrain study."""

    def load(name, **where):
        with (root / name).open() as file:
            return [
                dict(row, seed=int(row["seed"]))
                for row in csv.DictReader(file)
                if all(row[k] == v for k, v in where.items())
            ]

    expected = list(product(METHODS, SEEDS))
    cpu = index(load("flashmimic_g1_v1/cpu_budget30.csv", profile="nominal"), RUN, expected)
    receipts = index(load("mjwarp_g1/budget30.csv", profile="nominal", backend="cpu-v1"), RUN, expected)
    times = {m: [] for m in METHODS}
    clocks = index(
        load("budget30_g1_v1/comparison/speedrun.csv"), RUN, [k for k in expected if k[0] != FLASH]
    )
    for (method, _), clock in clocks.items():
        if clock["t100_status"] == "certified":
            times[method].append(float(clock["t100_seconds"]))
        elif clock["t100_status"] != "not_reached":
            raise ValueError("Unresolved flat coverage time")
    witnesses = index(
        [v for v in load("flashmimic_g1_v1/witnesses.csv", method=FLASH) if v["seed"] in SEEDS],
        RUN,
        product([FLASH], SEEDS),
    )
    curve = load("mjwarp_g1/curve.csv")
    if set(panels) != set(map(str, CUTS)) or any(len(v) not in (0, len(SEEDS)) for v in times.values()):
        raise ValueError("Require all three cutoffs and a complete set of clock outcomes")
    for t in CUTS:
        points = index([v for v in curve if int(v["budget_s"]) == t], RUN, expected)
        policies = index(panels[str(t)]["policies"], RUN, expected)
        for key, policy in policies.items():
            point, ref, receipt = points[key], cpu[key], receipts[key]
            if (
                point["policy_sha256"] != policy["policy_sha256"]
                or not math.isclose(float(point["save_s"]), policy["seconds"], rel_tol=0, abs_tol=1e-7)
                or not ref["policy_sha256"] == policy["final_policy_sha256"] == receipt["policy_sha256"]
                or receipt["summary_sha256"] != policy["flat_summary_sha256"]
                or (t == 1800 and ref["checkpoint_sha256"] != policy["checkpoint_sha256"])
            ):
                raise ValueError(f"Different policy, clock or flat receipt at {t} seconds for {key}")
            if key[0] == FLASH:
                witness = witnesses[key]
                if (
                    witness["checkpoints_sha256"] != policy["ledger_sha256"]
                    or int(witness["unresolved_100"]) != 0
                    or int(witness["min_witnessed_failures"]) <= 0
                ):
                    raise ValueError("FlashMimic full-coverage witnesses differ from the timed run")
    return times


def summarize(root, data):
    release.check(data)
    panels = data["panels"]
    clocks = match(root, panels)
    table = []
    for m, t in product(METHODS, CUTS):
        panel = panels[str(t)]
        cells = panel["cells"]
        core = cells["core"]["methods"][m]
        table.append(
            {
                "method": m,
                "cutoff_s": t,
                "median_save_s": round(
                    median(p["seconds"] for p in panel["policies"] if p["method"] == m), 6
                ),
                "t100_median_s": f"{median(clocks[m]):.2f}" if clocks[m] else "",
                "flat_window_rate": cells["flat"]["methods"][m]["rate"],
                "core_passed": core["passed"],
                "core_trials": core["n"],
                "core_rate": core["rate"],
                "core_low": core["interval"][0],
                "core_high": core["interval"][1],
                **{f"core_seed_{s}": core["seed_rates"][str(s)] for s in SEEDS},
                **{
                    f"{k}_rate": cells[k]["methods"][m]["rate"]
                    for k in ("slope", "up", "down", "platform", "rough", "boxes")
                },
                "net_loss": core["paired"]["net_loss"],
                "drop_given_flat": core["paired"]["drop_given_flat"],
                "loaded_stances": core["stances"],
                "support_rate": core["support_rate"],
                "slip_cm_s": core["slip_cm_s"],
            }
        )
    return table


def render(table, *, mobile=False):
    lookup = index(table, ("method", "cutoff_s"), product(METHODS, CUTS))
    width, height = (418, 542) if mobile else (982, 326)
    svg = xml.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        viewBox=f"0 0 {width} {height}",
        width=str(width),
        height=str(height),
        role="img",
        **{"aria-labelledby": "title desc"},
    )
    title = "Blind crossing success by training time"
    xml.SubElement(svg, "title", id="title").text = title
    xml.SubElement(svg, "desc", id="desc").text = (
        "Time to full flat coverage on BONES and mean pass rate across 256 windows, "
        "eight nonflat courses and three seeds at each cutoff. Development study only."
    )
    xml.SubElement(svg, "style").text = STYLE + ".earlier{fill:var(--pose)}.final{fill:var(--time)}"
    _rect(svg, 0, 0, width, height, "paper")
    _text(svg, 18, 31, title, 18 if mobile else 24, bold=True)
    if mobile:
        _text(svg, 18, 55, "Flat time is the median time to full BONES coverage.", 14, note=True)
    else:
        _text(svg, 18, 66, "Tracker", 15, note=True)
        _text(svg, 265, 66, "Full flat coverage", 15, note=True, end=True)
    for j, t in enumerate(CUTS):
        x = (18 + j * 132) if mobile else (306 + j * 224)
        _text(svg, x, 80 if mobile else 66, f"{t // 60} min", 15, bold=True)
    for i, m in enumerate(METHODS):
        y = 109 + i * 82 if mobile else 103 + i * 40
        grp = xml.SubElement(svg, "g", {"data-method": m})
        _text(grp, 18, y, LABELS[m], 16, bold=True)
        seconds = lookup[m, 1800]["t100_median_s"]
        text = (seconds + " s") if seconds else "Not reached"
        _text(grp, 399 if mobile else 265, y, ("Flat  " if mobile else "") + text, 15, end=True, note=True)
        for j, t in enumerate(CUTS):
            x, bar_y, span = (18 + j * 132, y + 34, 65) if mobile else (306 + j * 224, y, 135)
            value = lookup[m, t]["core_rate"]
            _rect(grp, x, bar_y - 11, span, 10, "rule", rx="2")
            _rect(grp, x, bar_y - 11, round(value * span, 3), 10, "final" if t == 1800 else "earlier", rx="2")
            _text(
                grp,
                x + span + (55 if mobile else 62),
                bar_y,
                f"{value:.1%}",
                14 if mobile else 16,
                end=True,
                bold=t == 1800,
                field=str(t),
            )
    _text(
        svg,
        18,
        height - 34 if mobile else height - 19,
        "G1  ·  CPU MuJoCo  ·  3 seeds  ·  8 core scenes",
        14,
        note=True,
    )
    _text(
        svg,
        18 if mobile else width - 18,
        height - 14 if mobile else height - 19,
        "Development study  ·  Bars span 0–100%",
        14,
        note=True,
        end=not mobile,
    )
    xml.indent(svg)
    return xml.tostring(svg, encoding="unicode") + "\n"


def write(root, study, out):
    table = summarize(root, read(study / "summary.json"))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "overview.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    for mobile in (False, True):
        name = "transfer-mobile.svg" if mobile else "transfer.svg"
        (out / name).write_text(render(table, mobile=mobile))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, help="Directory containing the aggregate summary.json")
    parser.add_argument("--benchmarks", type=Path, default=Path("benchmarks"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write(args.benchmarks, args.study, args.out)
