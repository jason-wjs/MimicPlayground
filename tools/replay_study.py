"""Build the matched Budget30 study independently of the four-method leaderboard."""

import argparse
import csv
import math
import re
import sys
from itertools import product
from pathlib import Path
from statistics import median

from mimicplayground.catalog import BONES
from mimicplayground.compare import read
from mimicplayground.conditions import _stamp
from mimicplayground.dashboard import load_group
from mimicplayground.sim import PROFILES
from tools.readme_chart import SEEDS, TRACKERS

FLASH = "flashmimic-sprint-88"
METHODS = {**TRACKERS, FLASH: "FlashMimic"}
CPU, GPU, REFERENCE = "cpu-v1", "mjwarp-ordered", "cpu-only"
BUDGETS = range(300, 1801, 300)
KEY = ("method", "seed", "profile")
RANKED = (
    "failed",
    "progress",
    "common_mpjpe_mm",
    "common_p95_mpjpe_mm",
    "common_joint_mae_deg",
    "common_end_effector_mm",
    "common_root_xy_cm",
    "common_p95_root_xy_cm",
    "common_foot_slide_cm_s",
    "common_target_rate_rad_s",
    "common_saturation",
)
# Keep a common scale per column across the three conditions.
METRICS = (
    ("failed", "Failures", 4000),
    ("common_mpjpe_mm", "Pose · mm", 30),
    ("common_root_xy_cm", "Root · cm", 20),
)


def index(rows, keys, expected):
    table = {tuple(r[k] for k in keys): r for r in rows}
    if len(rows) != len(table) or table.keys() != set(expected):
        raise ValueError(f"Missing, unexpected or repeated study rows for {keys}")
    return table


def matched(scores, parity, curves, replays):
    """Require complete, matched seeds. A coverage delta cannot identify flipped outcomes."""
    seeds = [str(s) for s in SEEDS]
    pairs = [
        r for r in parity if (r["library"], r["recipe"], r["sample"]) == ("bones", "budget30", "primary")
    ]
    pairs = index(pairs, KEY, product(METHODS, seeds, PROFILES))
    table = index(scores, (*KEY, "backend"), product(METHODS, seeds, PROFILES, (CPU, GPU)))
    points = index(
        [r for r in curves if int(r["budget_s"]) >= BUDGETS.start],
        ("method", "seed", "budget_s"),
        product(METHODS, seeds, map(str, BUDGETS)),
    )
    final = index([r for r in replays if r["mark_s"] == "1800"], ("seed",), product(seeds))
    first = index([r for r in replays if r["first_99"] == "1"], ("seed",), product(seeds))
    populations = {
        (int(r["common_success"]), int(r["common_steps"]), int(r["common_contact"])) for r in scores
    }
    if len(populations) != 1:
        raise ValueError("Cannot compare errors across different motion sets")
    common, steps, contact = populations.pop()
    if not 0 < contact <= common <= BONES.clips or steps < common:
        raise ValueError("Invalid shared success population")
    for point in points.values():
        timely = 0 < float(point["save_s"]) <= int(point["budget_s"])
        if not timely or not 0 <= int(point["failed"]) <= BONES.clips:
            raise ValueError("Invalid GPU learning curve")
    for method, seed in product(METHODS, seeds):
        point = points[method, seed, "1800"]
        nominal = table[method, seed, "nominal", GPU]
        if (
            point["failed"] != nominal["failed"]
            or point["gpu_summary_sha256"] != nominal["summary_sha256"]
            or point["policy_sha256"] != nominal["policy_sha256"]
        ):
            raise ValueError("Learning curve does not end at the paired GPU replay")
        if method == FLASH:
            proof, last = first[(seed,)], final[(seed,)]
            if not (
                0 < float(proof["save_s"]) <= float(point["save_s"])
                and int(proof["cpu_failed"]) <= BONES.milestones["99"] < int(proof["min_earlier_failures"])
                and last["ledger_sha256"] == proof["ledger_sha256"]
                and last["policy_sha256"] == point["policy_sha256"]
                and last["cpu_summary_sha256"] == table[method, seed, "nominal", CPU]["summary_sha256"]
            ):
                raise ValueError("FlashMimic pass and final result must share a training run")
        for profile in PROFILES:
            pair = pairs[method, seed, profile]
            if (
                int(pair["motions"]) != BONES.clips
                or pair["policy_sha256"] != point["policy_sha256"]
                or int(pair["common_success"]) < common
                or pair["mode"] != "ordered"
            ):
                raise ValueError("Expected a full BONES pair for the final policy")
            for engine, backend, flip in (("cpu", CPU, "lost"), ("gpu", GPU, "recovered")):
                score = table[method, seed, profile, backend]
                if (
                    score["policy_sha256"] != pair["policy_sha256"]
                    or score["save_s"] != point["save_s"]
                    or int(pair[flip]) < 0
                    or any(not 0 <= float(score[field]) < math.inf for field in RANKED)
                    or score["summary_sha256"] != pair[f"{engine}_summary_sha256"]
                    or score["failed"] != pair[f"{engine}_failed"]
                    or int(score["failed"]) + int(pair[flip]) + int(pair["common_success"]) != BONES.clips
                ):
                    raise ValueError("Paired outcomes differ from the selected replay")
    return table, pairs, points, median(float(r["save_s"]) for r in first.values()), common


def cpu_reference(table, rows, common):
    """Changing the successful population may change errors, never the replay itself."""
    seeds = [str(s) for s in SEEDS]
    reference = index(rows, KEY, product(METHODS, seeds, PROFILES))
    populations = {int(r["common_success"]) for r in rows}
    if len(populations) != 1:
        raise ValueError("Different CPU success sets")
    count = populations.pop()
    identity = ("save_s", "policy_sha256", "steps", "failed")
    for key, row in reference.items():
        paired = table[*key, CPU]
        if (
            any(row[k] != paired[k] for k in identity)
            or not common <= count <= BONES.clips - int(row["failed"])
            or any(not 0 <= float(row[field]) < math.inf for field, *_ in METRICS)
        ):
            raise ValueError("CPU reference differs from matched replay")
        table[*key, REFERENCE] = row
    return count


def label(method):
    from mimicplayground.dashboard import TRACKER_COLORS

    color = TRACKER_COLORS["flashmimic" if method == FLASH else method][0]
    return f'<th scope="row"><span class="key" style="background:{color}"></span>{METHODS[method]}</th>'


def ranking_changes(table, methods, profile):
    """Compare seed medians and preserve ties, even if the sort order would hide one."""

    def order(engine, field):
        scores = [median(float(table[m, str(s), profile, engine][field]) for s in SEEDS) for m in methods]
        return [sum(other < value for other in scores) for value in scores]

    return [field for field in RANKED if order(CPU, field) != order(GPU, field)]


def final_coverage(table, first):
    """A zero median can coexist with a failed final seed. Check each CPU replay."""
    passed = []
    notes = []
    for method, name in METHODS.items():
        scores = [table[method, str(s), "nominal", REFERENCE] for s in SEEDS]
        failures = [int(row["failed"]) for row in scores]
        if not any(failures):
            passed.append(name)
        elif median(failures) == 0:
            i = failures.index(max(failures))
            seed = SEEDS[i]
            hits = [
                r
                for r in first
                if r["method"] == method
                and int(r["seed"]) == seed
                and r["cpu_full"] == "1"
                and int(r["cpu_failed_at_least"]) == 0
            ]
            if len(hits) != 1 or not 0 < float(hits[0]["save_s"]) < float(scores[i]["save_s"]):
                raise ValueError("Expected the earlier full CPU pass for the final seed that regressed")
            seconds = float(hits[0]["save_s"])
            notes.append(
                f"<p>{name} had <strong>{failures[0]}, {failures[1]} and {failures[2]} failures</strong> "
                f"at the final CPU saves. Seed {seed} had already "
                f'<a href="https://github.com/jason-wjs/MimicPlayground/tree/main/benchmarks/mjwarp_g1#how-early-does-each-engine-report-perfect-coverage">'
                f"completed all motions at {seconds:,.2f} s</a> of training.</p>"
            )
    if not passed:
        raise ValueError("No tracker completed all final nominal CPU replays")
    return " and ".join(passed), "".join(notes)


def condition(table, pairs, profile, note=""):
    body, detail = [], []
    changed = 0
    for method in METHODS:
        rows = [(method, str(seed), profile) for seed in SEEDS]
        cells = []
        for field, _, limit in METRICS:
            fmt = ",.0f" if field == "failed" else ".2f"
            bars = []
            for backend, engine in ((REFERENCE, "CPU"), (CPU, "CPU"), (GPU, "GPU")):
                value = median(float(table[*key, backend][field]) for key in rows)
                if not 0 <= value <= limit:
                    raise ValueError(f"Invalid {field} or chart scale exceeded")
                bars.append(
                    f'<span class="measure {backend}" role="img" style="--width:{value / limit:.3%}" aria-label="{engine} {value:{fmt}}">'
                    f"<span>{value:{fmt}}</span></span>"
                )
            cells.append(f"<td>{''.join(bars)}</td>")
        body.append(f'<tr data-method="{method}">{label(method)}{"".join(cells)}</tr>')
        changes = []
        for key in rows:
            r = pairs[key]
            flips = int(r["lost"]) + int(r["recovered"])
            changed += flips
            changes.append(
                f"<td>{int(r['cpu_failed']):,} / {int(r['gpu_failed']):,}<span>{flips:,} changed</span></td>"
            )
        detail.append(f"<tr>{label(method)}{''.join(changes)}</tr>")
    same = len(RANKED) - len(ranking_changes(table, METHODS, profile))
    cases = len(METHODS) * len(SEEDS) * BONES.clips
    headers = "".join(f'<th scope="col">{title}</th>' for _, title, _ in METRICS)
    return f"""
    <section id="results-{profile}" aria-labelledby="label-{profile}">
      <table class="paired" aria-label="Median scores for each replay engine">
        <thead><tr><th scope="col">Tracker</th>{headers}</tr></thead>
        <tbody>{"".join(body)}</tbody>
      </table>
      {note}
      <p class="both">The engines ranked trackers in the same order on
        <strong>{same} of {len(RANKED)} <a href="https://github.com/jason-wjs/MimicPlayground/tree/main/benchmarks/mjwarp_g1#do-both-engines-rank-the-methods-the-same-way">metrics</a></strong>
        by seed median, including ties. They disagreed on pass or failure for
        <strong>{changed:,} of {cases:,}</strong> policy and motion pairs in this condition.</p>
      <details>
        <summary>Inspect CPU and GPU failures by seed</summary>
        <p>Each cell shows CPU / GPU failures, then how many motions passed on just one engine.
        A gain on one motion can hide a loss on another.</p>
        <table>
          <thead><tr><th>Tracker</th><th>Seed 1</th><th>Seed 2</th><th>Seed 3</th></tr></thead>
          <tbody>{"".join(detail)}</tbody>
        </table>
      </details>
    </section>"""


def learning_curves(points):
    """Plot all methods on the same log(1 + failures) scale, including exact zeros."""
    tracks = []
    for method in METHODS:
        values = [median(int(points[method, str(s), str(t)]["failed"]) for s in SEEDS) for t in BUDGETS]
        dots = [(i * 20, 25 - 5 * math.log10(1 + count)) for i, count in enumerate(values)]
        path = " ".join(f"{x},{y:.3f}" for x, y in dots)
        markers = "".join(f'<circle cx="{x}" cy="{y:.3f}" r="1.7"/>' for x, y in dots)
        line = f'<svg aria-hidden="true" viewBox="-2 -2 104 29"><polyline points="{path}"/>{markers}</svg>'
        cells = "".join(f"<td>{v:,}</td>" for v in values)
        tracks.append(f"<tr>{label(method)}<td>{line}</td>{cells}</tr>")
    return "".join(tracks)


def study(scores, parity, curves, replays, cpu, first):
    table, pairs, points, passed, common = matched(scores, parity, curves, replays)
    reference_count = cpu_reference(table, cpu, common)
    perfect, note = final_coverage(table, first)
    return {
        "PERFECT": perfect,
        "CPU_COMMON": f"{reference_count:,}",
        "CONDITIONS": "".join(condition(table, pairs, p, note if p == "nominal" else "") for p in PROFILES),
        "BUDGETS": "".join(f"<th>{t // 60} <span>min</span></th>" for t in BUDGETS),
        "CURVES": learning_curves(points),
        "PASS": f"{passed:,.2f}",
        "COMMON": f"{common:,}",
    }


def export_cpu(source, stream):
    """Write just public measurements and identities from a checked paired CPU report."""
    panel = load_group(source)
    folder = source if source.is_dir() else source.with_suffix("")
    manifest = read(folder / "dataset_manifest.json")
    conditions = panel.get("conditions")
    methods = {point["method"] for point in panel["fixed"]}
    if (
        (panel["scope"], panel["recipe"], manifest["mujoco"]) != (BONES.scope, "budget30", "3.7.0")
        or not conditions
        or conditions["manifest_sha256"] != _stamp(manifest)
        or not methods <= METHODS.keys()
    ):
        raise ValueError("Expected a paired BONES Budget30 CPU report for the study trackers")
    index(panel["fixed"], ("method", "seed"), product(methods, SEEDS))
    rows = []
    for point in panel["fixed"]:
        name = point["run"]
        identity = manifest["runs"][name]
        hashes = {key: identity[key] for key in ("policy_sha256", "checkpoint_sha256")}
        if not all(re.fullmatch("[a-f0-9]{64}", value) for value in hashes.values()):
            raise ValueError("Invalid final policy or checkpoint digest")
        for profile in PROFILES:
            prefix = "" if profile == "nominal" else profile + "_"
            errors = conditions["runs"][name][profile]
            rows.append(
                {
                    "method": point["method"],
                    "seed": point["seed"],
                    "save_s": f"{point['seconds']:.8f}",
                    "profile": profile,
                    "failed": point[prefix + "failed"],
                    "steps": point[prefix + "steps"],
                    "common_success": conditions["common"],
                    "common_mpjpe_mm": f"{errors['mpjpe_mm']:.8f}",
                    "common_root_xy_cm": f"{errors['root_xy_cm']:.8f}",
                    **hashes,
                }
            )
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=export_cpu.__doc__)
    parser.add_argument("source", type=Path, help="A paired report directory or its aggregate JSON")
    export_cpu(parser.parse_args().source, sys.stdout)
