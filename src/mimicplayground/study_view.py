"""Reduce unranked G1 studies to paired comparisons and matched repeats for offline use."""

import math

from .catalog import FULL, for_scope
from .compare import read
from .evaluate import SIZES
from .sim import PROFILES
from .study import LAYOUTS

SIDES = ("baseline", "candidate")
MEASURES = ("mpjpe_mm", "joint_mae_deg", "root_xy_cm", "target_rate_rad_s", "saturation")
OUTCOMES = ("common_success", "common_failed", "recovered", "lost")


def _integer(n, minimum=0):
    if type(n) is not int or n < minimum:
        raise ValueError("Invalid study count")
    return n


def _value(x):
    if type(x) not in (float, int) or not math.isfinite(x) or x < 0:
        raise ValueError("Invalid study measurement")
    return x


def profile(p):
    """Check a paired development profile and keep only aggregate error and outcome counts."""
    counts = {key: _integer(p[key]) for key in OUTCOMES}
    common = counts["common_success"]
    if sum(counts.values()) != SIZES["dev"] or set(p["paired"]) != (set(SIDES) if common else set()):
        raise ValueError("Study outcomes disagree with the paired sample")
    rows = [{"failed": counts["common_failed"] + counts[key]} for key in ("recovered", "lost")]
    if common:
        steps = set()
        for row, side in zip(rows, SIDES, strict=True):
            data = p["paired"][side]
            steps.add(_integer(data["steps"], common))
            row.update({k: _value(data[k]) for k in MEASURES})
            if "p95_mpjpe_mm" in data:
                row["p95_mpjpe_mm"] = _value(data["p95_mpjpe_mm"])
            if data["failed"] or data["progress"] != 1 or row["saturation"] > 1:
                raise ValueError("Invalid shared-success measurements")
        if len(steps) != 1:
            raise ValueError("Paired successes must have equal control lengths")
        if ("p95_mpjpe_mm" in rows[0]) != ("p95_mpjpe_mm" in rows[1]):
            raise ValueError("P95 MPJPE must be available on both sides of a comparison")
    return {**counts, "rows": rows}


def _checkpoint(row, limit):
    point = {"checkpoint_s": _value(row["checkpoint_s"])}
    if not 0 < point["checkpoint_s"] <= limit:
        raise ValueError("Study checkpoint outside the observer window")
    if "update" in row:
        point["update"] = _integer(row["update"])
    return point


def _comparisons(pair, precision, limit):
    if precision:
        stats = [pair["layouts"][side] for side in LAYOUTS]
        update = _integer(pair["update"], 1)
    else:
        stats = [pair["metrics"]]
    peaks = [_integer(r["gpu"]["peak_sampled_mib"], 1) for r in stats]
    if precision:
        if peaks[0] - peaks[1] != pair["sampled_mib_saved"]:
            raise ValueError("Study memory difference does not match observed peaks")
        loader = [_integer(r["loader_peak_bytes"], 1) / 2**20 for r in stats]
        earlier = pair.get("earlier_updates", [])
        if not isinstance(earlier, list):
            raise ValueError("Expected ordered precision comparisons")
        cases = [("fixed_update", _integer(item["update"], 1), item) for item in earlier]
        cases += [("fixed_update", update, pair["fixed_update"]), ("last_save", None, pair["last_save"])]
        fixed = None
    else:
        loader = []
        cases = [("duration", None, p) for p in pair["prefixes"]]
    if not cases:
        raise ValueError("Missing comparison")
    last, prior = None, 0
    for kind, target, case in cases:
        points = [_checkpoint(case[s], limit) for s in SIDES]
        cut = None
        if precision:
            if kind == "fixed_update":
                if any(p.get("update") != target for p in points):
                    raise ValueError("Unmatched updates in fixed-update view")
                if fixed and any(
                    p["checkpoint_s"] <= f["checkpoint_s"] or p["update"] <= f["update"]
                    for p, f in zip(points, fixed, strict=True)
                ):
                    raise ValueError("Expected increasing fixed updates and save times")
                fixed = points
            elif any(
                p["checkpoint_s"] < f["checkpoint_s"]
                or p.get("update", -1) < update
                or (p["checkpoint_s"] == f["checkpoint_s"]) != (p["update"] == update)
                for p, f in zip(points, fixed, strict=True)
            ):
                raise ValueError("Final save predates the fixed update")
        else:
            cut = _integer(case["cut_s"], 1)
            a, b = points
            if (
                not prior < a["checkpoint_s"] <= cut < b["checkpoint_s"]
                or last is not None
                and last != case["candidate"]
            ):
                raise ValueError("Inconsistent training duration checkpoints")
            prior, last = cut, case["candidate"]
        if set(case["profiles"]) != set(PROFILES):
            raise ValueError("Missing study condition")
        yield {
            "kind": kind,
            "cut": cut,
            "peaks": peaks,
            "loader_mib": loader,
            "points": points,
            "profiles": {p: profile(case["profiles"][p]) for p in PROFILES},
        }


def mark_repeats(rows, source):
    """Link the three comparison seeds only within a single validated report."""
    groups = {}
    for row in rows:
        if row["seed"] not in (1, 2, 3):
            continue
        kind = row["kind"]
        if kind in ("fixed_update", "fixed_updates"):
            target = tuple((point.get("variant"), point["update"]) for point in row["points"])
        else:
            target = row["cut"]
        groups.setdefault((kind, target), []).append(row)
    for i, matches in enumerate(groups.values()):
        if sorted(r["seed"] for r in matches) == [1, 2, 3]:
            for row in matches:
                row["repeat"] = f"{source}-{i}"


def series(paths):
    rows, seen = [], set()
    for i, path in enumerate(paths):
        start = len(rows)
        data = read(path)
        spec = for_scope(data["scope"])
        method, recipe, budget = data["method"], data["recipe"], _integer(data["budget_s"], 60)
        native = recipe == "native6h" and method == "nablamimic" and budget == 21600
        precision = data["contrast"] == "joint_velocity_precision"
        layout = data.get("training_reference")
        if (
            data["schema"] != "g1-study-v1"
            or data["diagnostic_only"] is not True
            or data["clips"] != SIZES["dev"]
            or data["split"] != "dev"
            or not data["pairs"]
            or data["protocol"] != spec.protocol
            or budget > 86400
            or not native
            and (recipe != "study" or method not in ("partymimic", "mimicnow", "xmimic"))
            or precision
            and (method != "partymimic" or spec is not FULL)
            or not precision
            and data["contrast"] != "training_duration"
            or layout not in (None, "stream", *LAYOUTS)
            or precision
            and layout is not None
        ):
            raise ValueError("Expected an unranked G1 training study")
        targets = None
        for group in data["pairs"]:
            seed = _integer(group["seed"])
            cases = list(_comparisons(group, precision, 22800 if native else budget))
            if precision:
                steps = [case["points"][0]["update"] for case in cases[:-1]]
                if targets is not None and targets != steps:
                    raise ValueError("Expected the same fixed updates in every seed")
                targets = steps
            for case in cases:
                position = case["points"][0]["update"] if case["kind"] == "fixed_update" else case["cut"]
                key = (spec.scope, method, seed, budget, layout, case["kind"], position)
                if key in seen:
                    raise ValueError("Duplicate study comparison")
                seen.add(key)
                rows.append(
                    {
                        "title": spec.title,
                        "method": method,
                        "seed": seed,
                        "budget": budget,
                        "layout": layout,
                        **case,
                    }
                )
        mark_repeats(rows[start:], f"study-{i}")
    return rows
