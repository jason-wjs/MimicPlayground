"""Build a network-free explorer from public aggregates, never from motion rows."""

import json
import math
import re
from pathlib import Path

from .catalog import for_scope
from .compare import RULES, read

# The public schema deliberately excludes filenames, commands, GPU IDs and per-clip evidence.
IDENT = ("run", "method", "seed", "recipe")
METRICS = [
    "seconds",
    "failed",
    "count",
    "steps",
    "progress",
    "mpjpe_mm",
    "p95_mpjpe_mm",
    "joint_deg",
    "p95_joint_deg",
    "root_xy_cm",
    "p95_root_xy_cm",
    "end_effector_mm",
    "p95_end_effector_mm",
    "delay20_failed",
    "delay20_steps",
    "delay20_progress",
    "delay20_mpjpe_mm",
    "dr_failed",
    "dr_steps",
    "dr_progress",
    "dr_drop_pp",
    "dr_mpjpe_mm",
    "saturation",
    "rate",
    "foot_slide_cm_s",
    "contact_clips",
    "last_logged_iteration",
    "logged_steps",
    "median_iters_s",
    "p99_ms",
    "latency_samples",
    "clips_loaded",
    "shards_loaded",
    "onnx_max_abs_error",
]
SPEED = ("time_to_coverage_s", "resolution_s", "time_to_quality_s")
SERIES = ("seconds", "failed", "mpjpe_mm")
PLACEHOLDER = '<script type="application/json" id="mplay-data">'
LINKS = (
    ("fixed_budget.csv", "Fixed budget CSV"),
    ("speedrun.csv", "Speedrun CSV"),
    ("pareto.json", "Frontier"),
    ("paired.json", "Paired tests"),
    ("dataset_manifest.json", "Manifest"),
)


def _numbers(data, keys):
    values = {k: data[k] for k in keys if k in data}
    if any(v is not None and (type(v) not in (int, float) or not math.isfinite(v)) for v in values.values()):
        raise ValueError("Expected finite public measurements")
    return values


def _point(row, spec, recipe):
    if (
        row.get("complete") is not True
        or row.get("full") is not True
        or row["count"] != spec.clips
        or row.get("scope", spec.scope) != spec.scope
        or row["recipe"] != recipe
        or type(row["seed"]) is not int
        or not 0 < row["seconds"] <= RULES["budget_s"]
        or any(
            type(row[k]) is not int or not 0 <= row[k] <= spec.clips
            for k in ("failed", "delay20_failed", "dr_failed")
        )
    ):
        raise ValueError("Only complete, comparable three-profile replays belong in a result group")
    for field in ("run", "method", "recipe"):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_+.-]{0,100}", row[field]):
            raise ValueError("Use a short public identifier")
    return {k: row[k] for k in IDENT} | _numbers(row, METRICS)


def _speed(row, last):
    levels = {}
    for level, observation in row["milestones"].items():
        status = observation["status"]
        times = _numbers(observation, ("seconds", "observed_s"))
        certified = times.get("seconds")
        seen = times.get("observed_s")
        if (
            level not in RULES["milestones"]
            or status not in ("certified", "unresolved", "not_reached")
            or (certified is not None) != (status == "certified")
            or certified is not None
            and seen != certified
            or seen is not None
            and (status == "not_reached" or not 0 < seen <= last["seconds"])
        ):
            raise ValueError("Invalid speedrun evidence")
        levels[level] = {"status": status, **times}
    if "100" not in levels or levels["100"].get("seconds") != row.get("time_to_coverage_s"):
        raise ValueError("Coverage time lacks the corresponding certificate")
    screen = [_numbers(p, SERIES) for p in row.get("screen", [])]
    previous = 0
    for p in screen:
        if not previous < p["seconds"] <= last["seconds"] or not 0 <= p["failed"] <= 4096:
            raise ValueError("Expected ordered screening checkpoints")
        previous = p["seconds"]
    return {"run": row["run"], **_numbers(row, SPEED), "milestones": levels, "screen": screen}


def _pair(data):
    result = {}
    for p in data.get("seeds", []):
        nominal = p["profiles"]["nominal"]
        shared = nominal.get("paired", {})
        result[str(p["seed"])] = {
            **_numbers(nominal, ("common_success", "recovered", "lost", "common_failed")),
            **{
                key: _numbers(shared.get(key, {}), ("mpjpe_mm", "root_xy_cm"))
                for key in ("baseline", "candidate")
            },
            **{
                k: [s for s in p.get(k, []) if re.fullmatch(r"[a-z0-9_.]+", s)]
                for k in ("improved", "regressions")
            },
        }
    return {"eligible": data.get("eligible"), "seeds": result}


def group(data, manifest=None, pairs=None):
    """Separate protocol, recipe and calibration from comparison runs."""
    spec = for_scope(data["scope"])
    recipe = data["fixed_budget"][0]["recipe"]
    fixed = [_point(row, spec, recipe) for row in data["fixed_budget"]]
    by_run = {r["run"]: r for r in fixed}
    if len(by_run) != len(fixed) or len({(r["method"], r["seed"]) for r in fixed}) != len(fixed):
        raise ValueError("Duplicate run, method or seed")
    seeds = {r["seed"] for r in fixed}
    if RULES["calibration_seed"] in seeds and len(seeds) > 1:
        raise ValueError("Calibration requires a separate result group")
    cohort = (
        "calibration"
        if RULES["calibration_seed"] in seeds
        else ("comparison" if seeds <= set(RULES["formal_seeds"]) else "additional")
    )
    front = [_point(r, spec, recipe) for r in data["pareto"]]
    for row in front:
        last = by_run.get(row["run"])
        if (
            not last
            or row["failed"]
            or row["seconds"] > last["seconds"]
            or any(row[k] != last[k] for k in IDENT)
        ):
            raise ValueError("Pareto entry lacks full nominal coverage or a matching run")
    if len(data["speedrun"]) != len(fixed) or {r["run"] for r in data["speedrun"]} != set(by_run):
        raise ValueError("Missing or duplicate speedrun evidence")
    speeds = [_speed(r, by_run[r["run"]]) for r in data["speedrun"]]
    methods = {r["method"] for r in fixed}
    baseline = (manifest or {}).get("baseline")
    if manifest and (
        manifest["protocol"] != spec.protocol
        or manifest["recipe"] != recipe
        or manifest["clips"] != spec.clips
        or set(manifest["runs"]) != set(by_run)
    ):
        raise ValueError("Manifest does not match public aggregates")
    return {
        "scope": spec.scope,
        "protocol": spec.protocol,
        "title": spec.title,
        "clips": spec.clips,
        "frames": spec.frames,
        "recipe": recipe,
        "cohort": cohort,
        "fixed": fixed,
        "speed": speeds,
        "pareto": front,
        "baseline": baseline if baseline in methods else None,
        "comparisons": {k: _pair(v) for k, v in (pairs or {}).items() if k in methods},
        "gates": _numbers(data.get("gates") or {}, METRICS),
    }


def load_group(path):
    """Read either the JSON output of mplay report or an already generated standalone report."""
    if path.is_dir():
        source = (path / "report.html").read_text()
        _, marker, tail = source.partition(PLACEHOLDER)
        if not marker:
            raise ValueError("This older report requires the original aggregate JSON with screen curves")
        doc = json.loads(tail.split("</script>", 1)[0])
        if doc["version"] != 1 or len(doc["groups"]) != 1:
            raise ValueError("Expected a single versioned release")
        panel = doc["groups"][0]
        data = {"scope": panel["scope"], "speedrun": panel["speed"], "gates": panel["gates"]}
        for key, name in (("fixed_budget", "fixed"), ("pareto", "pareto")):
            data[key] = [r | {"full": True, "complete": True} for r in panel[name]]
        folder = path
    else:
        data, folder = read(path), path.with_suffix("")
    manifest = folder / "dataset_manifest.json"
    pairs = folder / "paired.json"
    return group(
        data, read(manifest) if manifest.is_file() else None, read(pairs) if pairs.is_file() else None
    )


def render(groups, *, release=False):
    """The only dynamic HTML is safe JSON plus a fixed set of relative download links."""
    if not groups:
        raise ValueError("At least one result group is required")
    data = json.dumps({"version": 1, "groups": groups}, separators=(",", ":"), allow_nan=False)
    for s in ("<", ">", "&"):
        data = data.replace(s, f"\\u{ord(s):04x}")
    template = Path(__file__).with_name("dashboard.html").read_text()
    links = "".join(f'<a href="{path}">{text}</a>' for path, text in LINKS) if release else ""
    return template.replace("@@DOWNLOADS@@", links).replace("@@DATA@@", data)


def build(paths, out):
    groups = [load_group(path) for path in paths]
    labels = {(g["scope"], g["recipe"], g["cohort"]) for g in groups}
    if len(groups) != len(labels):
        raise ValueError("Build a single report for each dataset, recipe and cohort")
    doc = render(groups)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as f:
        f.write(doc)
    return {"groups": len(groups), "runs": sum(len(g["fixed"]) for g in groups), "path": str(out)}
