"""Check arithmetic in an aggregate terrain report without reading any private motion data."""

import math
import re
from collections import Counter
from dataclasses import asdict
from itertools import pairwise

from ..catalog import BONES
from ..compare import read
from ..data import sha
from ..nominations import valid_digest
from . import queue, report
from .freeze import COUNT, HORIZON, PROTOCOL
from .metrics import RULES
from .scenes import SCENES, digest

COUNTS = (
    "passed",
    "survived",
    "crossed",
    "stable",
    "wall_hits",
    "stances",
    "supported",
    "loaded_foot_frames",
)
PAIRS = ("both", "lost", "gained", "neither")
EVIDENCE = (
    "policy_sha256",
    "final_policy_sha256",
    "checkpoint_sha256",
    "check_sha256",
    "training_sha256",
    "run_sha256",
    "ledger_sha256",
    "export_sha256",
    "flat_summary_sha256",
    "trace_sha256",
    "trials_sha256",
)
FAILURES = {
    "fall_after_goal",
    "fall_before_goal",
    "body_contact",
    "off_route",
    "no_progress",
    "no_interaction",
    "unstable_finish",
    "tracking",
}
SELECTION_REASONS = {
    "too_short",
    "low_displacement",
    "fast",
    "posture",
    "curved",
    "reverse",
    "non_forward",
    "late_arrival",
    "invalid_rotation",
    "penetration",
    "self_penetration",
    "approach",
    "airborne",
    "eligible",
}


def _require(condition, message):
    if not condition:
        raise ValueError(f"Invalid terrain report — {message}")


def _fields(obj, names, *extra):
    # The public HTML contains the complete aggregate, including metadata.
    _require(isinstance(obj, dict) and obj.keys() == {*names.split(), *extra}, "non-public or missing fields")


def _metadata(data):
    _fields(
        data,
        "protocol diagnostic_only budget_s sensor manifest_sha256 selection_sha256 source coverage "
        "mujoco xml_sha256 numpy ort batch scenes rules implementation replay seeds panels trials changes",
    )
    _fields(data["source"], "scope protocol revision split ids_sha256 states fixture_sha256 init")
    _fields(data["replay"], "runner_sha256 journal_sha256 transaction_sha256 chunk")
    _fields(
        data["implementation"],
        "freeze mimicplayground.controller mimicplayground.g1 mimicplayground.nabla mimicplayground.sim "
        "mimicplayground.terrain.physics mimicplayground.terrain.scenes mimicplayground.terrain.metrics",
    )
    for info in data["scenes"].values():
        _fields(info, "geometry geometry_sha256 model_sha256")
    coverage = data["coverage"]
    _fields(
        coverage,
        "source_clips flat_assigned reasons compatible_groups selected_groups selected_actors speed_ranges_m_s",
    )
    ranges = coverage["speed_ranges_m_s"]
    _require(
        data["source"]["revision"] in ("local-v003", BONES.revision)
        and all(re.fullmatch(r"[0-9][a-zA-Z0-9.+_-]{0,63}", data[k]) for k in ("mujoco", "numpy", "ort"))
        and coverage["reasons"].keys() <= SELECTION_REASONS
        and len(ranges) == 4
        and all(len(band) == 2 and 0 < band[0] <= band[1] <= 2.2 for band in ranges)
        and all(a[1] <= b[0] for a, b in pairwise(ranges)),
        "runtime, source or motion selection",
    )


def _interval(pair, low, high=1):
    _require(len(pair) == 2 and low - 1e-12 <= pair[0] <= pair[1] <= high + 1e-12, "interval")


def _equal(x, y):
    return (
        x is None
        and y is None
        or (type(x) in (int, float) and type(y) in (int, float) and math.isclose(x, y, abs_tol=1e-12))
    )


def _cell(row, flat, seeds, n, levels, name):
    _fields(
        row,
        "n rate interval seed_rates failures paired mean_route_progress interacted "
        "support_rate slip_cm_s load_n_sum",
        *COUNTS,
    )
    _fields(row["paired"], "net_loss loss_interval drop_given_flat", *PAIRS)
    total = n * levels * len(seeds)
    yes = row["passed"]
    counts = row["failures"]
    _require(
        row["n"] == total
        and set(counts) <= FAILURES
        and sum(counts.values()) + yes == total
        and all(type(x) is int and x >= 0 for x in [*counts.values(), *(row[k] for k in COUNTS)])
        and yes <= row["stable"] <= row["survived"] <= total
        and row["stable"] <= row["crossed"] <= total
        and row["survived"] + counts.get("fall_before_goal", 0) + counts.get("fall_after_goal", 0) == total
        and counts.get("fall_after_goal", 0) <= row["crossed"] <= total - counts.get("fall_before_goal", 0)
        and row["wall_hits"] <= total
        and 0 <= row["mean_route_progress"] <= 1
        and _equal(row["rate"], yes / total),
        "pass or failure totals",
    )
    _require(
        (
            row["interacted"] is None
            if name == "flat"
            else type(row["interacted"]) is int and yes <= row["interacted"] <= total
        ),
        "interaction count",
    )
    rates = row["seed_rates"]
    _require(
        set(rates) == set(map(str, seeds))
        and _equal(sum(rates.values()) / len(seeds), yes / total)
        and all(0 <= r <= 1 and _equal(r * n * levels, round(r * n * levels)) for r in rates.values()),
        "seed rates",
    )
    pair = row["paired"]
    both, lost, gained, neither = (pair[k] for k in PAIRS)
    _require(
        all(type(pair[k]) is int and pair[k] >= 0 for k in PAIRS)
        and both + lost + gained + neither == total
        and both + lost == flat["passed"] * levels
        and both + gained == yes
        and _equal(pair["net_loss"], (lost - gained) / total)
        and _equal(pair["drop_given_flat"], lost / (both + lost) if both + lost else None)
        and (name != "flat" or lost + gained == 0),
        "paired flat transitions",
    )
    _interval(row["interval"], 0)
    _interval(pair["loss_interval"], -1)
    stances = row["stances"]
    load = row["load_n_sum"]
    _require(
        row["supported"] <= stances
        and stances * RULES.min_stance <= row["loaded_foot_frames"] <= 2 * HORIZON * total
        and _equal(row["support_rate"], row["supported"] / stances if stances else None)
        and math.isfinite(load)
        and load >= RULES.load_n * row["loaded_foot_frames"]
        and bool(load) == bool(row["loaded_foot_frames"])
        and (
            (row["slip_cm_s"] is None)
            if not load
            else math.isfinite(row["slip_cm_s"]) and row["slip_cm_s"] >= 0
        ),
        "contact denominators",
    )


def check_cells(cells, seeds, n):
    groups = dict(report._groups())
    _require(set(cells) == set(groups), "scene groups")
    for key, scenes in groups.items():
        cell = cells[key]
        _fields(cell, "scenes methods shared")
        _require(cell["scenes"] == scenes and set(cell["methods"]) == set(report.METHODS), "method panel")
        common = cell["shared"]
        _fields(common, "motions pairs scene_pairs qualified_scenes means")
        counts = {s: cells[s]["shared"]["pairs"] for s in scenes}
        qualified = sum(v >= report.MIN_SHARED for v in counts.values())
        _require(
            all(type(v) is int and 0 <= v <= n for v in counts.values())
            and type(common["motions"]) is int
            and max(counts.values()) <= common["motions"] <= min(n, common["pairs"])
            and common["pairs"] == sum(counts.values())
            and common["scene_pairs"] == counts
            and common["qualified_scenes"] == qualified
            and (common["means"] is None) == (qualified < len(scenes)),
            "shared denominator",
        )
        if common["means"] is not None:
            _require(
                set(common["means"]) == set(report.METHODS)
                and all(
                    set(q) == set(report.QUALITY) and all(math.isfinite(v) and v >= 0 for v in q.values())
                    for q in common["means"].values()
                ),
                "shared pose error",
            )
            _require(
                all(
                    _equal(v, sum(cells[s]["shared"]["means"][m][k] for s in scenes) / len(scenes))
                    for m, metrics in common["means"].items()
                    for k, v in metrics.items()
                ),
                "shared scene means",
            )
        for method, row in cell["methods"].items():
            flat = cells["flat"]["methods"][method]
            _cell(row, flat, seeds, n, len(scenes), key)
            _require(common["pairs"] * len(seeds) <= row["paired"]["both"], "shared successes")
            children = [cells[k]["methods"][method] for k in scenes]
            _require(
                all(row[k] == sum(v[k] for v in children) for k in COUNTS)
                and all(row["paired"][k] == sum(v["paired"][k] for v in children) for k in PAIRS)
                and (key == "flat" or row["interacted"] == sum(v["interacted"] for v in children))
                and _equal(
                    row["mean_route_progress"],
                    sum(v["mean_route_progress"] for v in children) / len(children),
                )
                and Counter(row["failures"]) == sum((Counter(v["failures"]) for v in children), Counter())
                and all(
                    _equal(rate, sum(v["seed_rates"][s] for v in children) / len(children))
                    for s, rate in row["seed_rates"].items()
                )
                and _equal(row["load_n_sum"], sum(v["load_n_sum"] for v in children))
                and _equal(
                    (row["slip_cm_s"] or 0) * row["load_n_sum"],
                    sum((v["slip_cm_s"] or 0) * v["load_n_sum"] for v in children),
                ),
                "group totals disagree with levels",
            )


def check_contrasts(panel):
    rows = panel["core_contrasts"]
    core = panel["cells"]["core"]["methods"]
    flat = panel["cells"]["flat"]["methods"]
    _require(len(rows) == len(report.CONTRASTS), "incomplete method contrasts")
    for (a, b), row in zip(report.CONTRASTS, rows, strict=True):
        _fields(
            row,
            "left right n left_only right_only difference interval seed_differences change_from_flat change_interval",
        )
        left, right = row["left_only"], row["right_only"]
        total = core[a]["n"]
        diff = core[a]["rate"] - core[b]["rate"]
        seeds = row["seed_differences"]
        _require(
            (row["left"], row["right"]) == (a, b)
            and row["n"] == total
            and type(left) is int
            and type(right) is int
            and 0 <= left <= min(core[a]["passed"], total - core[b]["passed"])
            and 0 <= right <= min(core[b]["passed"], total - core[a]["passed"])
            and left - right == core[a]["passed"] - core[b]["passed"]
            and _equal(row["difference"], diff)
            and _equal(row["change_from_flat"], diff - (flat[a]["rate"] - flat[b]["rate"]))
            and seeds.keys() == core[a]["seed_rates"].keys()
            and all(_equal(v, core[a]["seed_rates"][s] - core[b]["seed_rates"][s]) for s, v in seeds.items()),
            "paired method contrast",
        )
        _interval(row["interval"], -1)
        _interval(row["change_interval"], -2, 2)


def _check_changes(data):
    panels = data["panels"]
    keys = {f"{a}-{b}" for a in panels for b in panels if int(a) < int(b)}
    _require(set(data["changes"]) == keys, "time pairs")
    for pair, groups in data["changes"].items():
        a, b = pair.split("-")
        _require(set(groups) == set(dict(report._groups())), "time pair scenes")
        for name, methods in groups.items():
            _require(set(methods) == set(report.METHODS), "time pair methods")
            for method, v in methods.items():
                _fields(v, "n gained lost change interval")
                before = panels[a]["cells"][name]["methods"][method]
                after = panels[b]["cells"][name]["methods"][method]
                gained, lost = v["gained"], v["lost"]
                _require(
                    v["n"] == before["n"]
                    and type(gained) is int
                    and type(lost) is int
                    and 0 <= lost <= before["passed"]
                    and 0 <= gained <= before["n"] - before["passed"]
                    and gained - lost == after["passed"] - before["passed"]
                    and all(
                        v[k] == sum(groups[s][method][k] for s in panels[a]["cells"][name]["scenes"])
                        for k in ("gained", "lost")
                    )
                    and _equal(v["change"], (gained - lost) / before["n"]),
                    "time pair transitions",
                )
                _interval(v["interval"], -1)


def check(data):
    _metadata(data)
    seeds = data["seeds"]
    source = data["source"]
    coverage = data["coverage"]
    _require(
        data["protocol"] == PROTOCOL
        and data["diagnostic_only"] is True
        and data["sensor"] == "blind"
        and data["batch"] == 1
        and data["budget_s"] == 1800
        and data["rules"] == asdict(RULES)
        and seeds in ([1], [1, 2, 3])
        and valid_digest(data["selection_sha256"])
        and valid_digest(data["manifest_sha256"]),
        "protocol",
    )
    _require(
        valid_digest(data.get("xml_sha256"))
        and all(map(valid_digest, data["implementation"].values()))
        and all(
            valid_digest(data["replay"].get(k))
            for k in ("runner_sha256", "journal_sha256", "transaction_sha256")
        )
        and data["replay"]["chunk"] > 0
        and all(valid_digest(source.get(k)) for k in ("states", "fixture_sha256", "ids_sha256")),
        "input provenance",
    )
    _require(
        source["scope"] == BONES.scope
        and source["init"] == "p_init"
        and source["split"] == "full"
        and source["protocol"] == BONES.protocol
        and all(type(v) is int and v >= 0 for v in coverage["reasons"].values())
        and coverage["flat_assigned"]
        == coverage["source_clips"]
        == sum(coverage["reasons"].values())
        == BONES.clips
        and coverage["selected_groups"]
        == COUNT
        <= coverage["compatible_groups"]
        <= coverage["reasons"]["eligible"]
        and 0 < coverage["selected_actors"] <= COUNT,
        "BONES inventory",
    )
    _require(
        set(data["scenes"]) == set(SCENES)
        and all(
            digest(info["geometry"]) == SCENES[k].digest == info["geometry_sha256"]
            and valid_digest(info["model_sha256"])
            for k, info in data["scenes"].items()
        ),
        "course geometry",
    )
    panels = data["panels"]
    _require(
        set(panels) in ({"1800"}, {"600", "1200", "1800"})
        and data["trials"] == sum(p["trials"] for p in panels.values()),
        "sweeps",
    )
    saves = set()
    cohort = {}
    versions = {}
    for time, panel in panels.items():
        _fields(
            panel,
            "cohort_sha256 policies seeds methods motions trials core_with_flat bootstrap "
            "min_shared_motions core_contrasts cells",
        )
        policies = panel["policies"]
        _require(
            panel["seeds"] == seeds
            and panel["bootstrap"] == report.BOOTSTRAP
            and panel["min_shared_motions"] == report.MIN_SHARED
            and valid_digest(panel["cohort_sha256"])
            and panel["motions"] == COUNT
            and panel["methods"] == list(report.METHODS)
            and len(policies) == len(seeds) * len(report.METHODS)
            and panel["trials"] == len(policies) * COUNT * len(SCENES)
            and panel["core_with_flat"] == len(policies) * COUNT * 9
            and {(p["method"], p["seed"]) for p in policies}
            == {(m, s) for m in report.METHODS for s in seeds},
            "incomplete sweep",
        )
        for p in policies:
            key = (p["method"], p["seed"])
            _require(all(valid_digest(p.get(k)) for k in EVIDENCE), "policy provenance")
            _fields(
                p,
                "method seed seconds interface onnx_max_abs_error count steps v1_flat_checks",
                *EVIDENCE,
            )
            identity = tuple(p[k] for k in report.RUN_FIELDS)
            version = (p["training_sha256"], p["interface"])
            h = p["policy_sha256"]
            _require(
                queue.fresh_save(int(time), p["seconds"])
                and (h == p["final_policy_sha256"]) == (time == "1800")
                and math.isfinite(p["onnx_max_abs_error"])
                and p["onnx_max_abs_error"] >= 0
                and p["interface"] in ("standard", "pose", "residual")
                and h not in saves
                and p["count"] == len(SCENES) * COUNT
                and type(p["steps"]) is int
                and p["count"] <= p["steps"] <= p["count"] * HORIZON
                and p["v1_flat_checks"] == COUNT
                and versions.setdefault(p["method"], version) == version
                and cohort.setdefault(key, identity) == identity,
                "policy provenance",
            )
            saves.add(h)
        check_cells(panel["cells"], seeds, COUNT)
        check_contrasts(panel)
    _check_changes(data)


def dashboard(root, out):
    from .view import html

    data = read(root / "summary.json")
    check(data)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as f:
        f.write(html("dashboard", data))
    return {"file": str(out), "trials": data["trials"], "diagnostic_only": True}


def verify(root):
    path = root / "summary.json"
    data = read(path)
    check(data)
    return {
        "diagnostic_only": True,
        "verified_aggregates": True,
        "trials": data["trials"],
        "summary_sha256": sha(path),
    }
