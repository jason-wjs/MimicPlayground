"""Recompute the protocol guards in either direction for two fully paired methods."""

import math

import numpy as np

from .compare import RULES, improvements, regression
from .sim import PROFILES

SEEDS = RULES["formal_seeds"]
FIELDS = ("mpjpe_mm", "root_xy_cm", "target_rate_rad_s", "saturation", "foot_slide_cm_s")
METRICS = (*FIELDS, "p95_mpjpe_mm")


def sample(rows):
    """Retain nominal columns in clip-ID order. A missing contact measurement becomes NaN."""
    return {
        k: np.fromiter((rows[i]["nominal"][k] for i in range(len(rows))), dtype=dtype, count=len(rows))
        for k, dtype in [("steps", np.int64), *[(v, np.float64) for v in FIELDS]]
    }


def _means(side, common, contacts):
    metrics = {k: float(side[k][common].mean()) for k in FIELDS if k != "foot_slide_cm_s"}
    metrics["p95_mpjpe_mm"] = float(np.percentile(side["mpjpe_mm"][common], 95))
    metrics["foot_slide_cm_s"] = float(side["foot_slide_cm_s"][contacts].mean()) if contacts.any() else None
    return metrics


def _seed(seed, names, failed, samples):
    a, b = (samples[name] for name in names)
    common = ~failed[names[0]]["nominal"] & ~failed[names[1]]["nominal"]
    if not np.array_equal(a["steps"][common], b["steps"][common]):
        raise ValueError("Inconsistent control lengths on shared successes")
    contacts = common & ~np.isnan(a["foot_slide_cm_s"]) & ~np.isnan(b["foot_slide_cm_s"])
    return {
        "seed": seed,
        "common_success": int(common.sum()),
        "contact_clips": int(contacts.sum()),
        "steps": int(a["steps"][common].sum()),
        "paired": [_means(side, common, contacts) for side in (a, b)] if common.any() else [],
    }


def collect(pairs, repeats, failed, samples):
    result = []
    for pair in pairs:
        methods = pair["methods"]
        runs = [repeats[m]["runs"] for m in methods]
        trials = [
            _seed(seed, names, failed, samples)
            for seed, names in zip(SEEDS, zip(*runs, strict=True), strict=True)
        ]
        result.append({"methods": methods.copy(), "seeds": trials})
    return result


def _counts(matrix, index, reverse=False):
    """Reduce the six-policy failure patterns to one pair of seeds."""
    flags = [[0, 0], [0, 0]]
    bit = 1 << index
    for i, row in enumerate(matrix):
        for j, n in enumerate(row):
            flags[bool(i & bit)][bool(j & bit)] += n
    return {
        "common_success": flags[0][0],
        "common_failed": flags[1][1],
        "lost": flags[1][0] if reverse else flags[0][1],
        "recovered": flags[0][1] if reverse else flags[1][0],
    }


def _valid(means, contacts):
    return (
        isinstance(means, dict)
        and means.keys() == set(METRICS)
        and all(
            v is None
            if k == "foot_slide_cm_s" and not contacts
            else type(v) in (float, int) and math.isfinite(v) and v >= 0
            for k, v in means.items()
        )
        and means["saturation"] <= 1
    )


def _check_totals(s, row, measures):
    """A subset cannot contribute more than the full sum of a nonnegative measurement."""
    common = s["common_success"]
    if "steps" in row and (
        row["steps"] - s["steps"] < row["count"] - common
        or row["count"] == common
        and s["steps"] != row["steps"]
    ):
        raise ValueError("Shared duration differs from ranked steps")
    for name, value in measures.items():
        key = "rate" if name == "target_rate_rad_s" else name
        if key not in row or value is None:
            continue
        if key == "foot_slide_cm_s":
            shared, total = s["contact_clips"], row["contact_clips"]
        else:
            shared, total = common, row["count"]
        actual = row[key]
        if (
            total < shared
            or actual is None
            or total == shared
            and not math.isclose(value, actual, rel_tol=1e-10)
            or key != "p95_mpjpe_mm"
            and value * shared > actual * total * (1 + 1e-10)
        ):
            raise ValueError("Common-success measurement conflicts with ranked totals")


def check(inputs, pairs, points):
    fixed = {(row["method"], row["seed"]): row for row in points.values()}
    if not isinstance(inputs, list) or len(inputs) != len(pairs):
        raise ValueError("Expected one set of checks per method pair")
    for record, pair in zip(inputs, pairs, strict=True):
        if (
            not isinstance(record, dict)
            or record.keys() != {"methods", "seeds"}
            or record["methods"] != pair["methods"]
            or not isinstance(record["seeds"], list)
            or len(record["seeds"]) != len(SEEDS)
        ):
            raise ValueError("Different methods or missing comparison seeds")
        for i, s in enumerate(record["seeds"]):
            common = _counts(pair["profiles"]["nominal"]["failures"], i)["common_success"]
            if (
                not isinstance(s, dict)
                or s.keys() != {"seed", "common_success", "contact_clips", "steps", "paired"}
                or any(type(s[k]) is not int for k in ("seed", "common_success", "contact_clips", "steps"))
                or s["seed"] != SEEDS[i]
                or s["common_success"] != common
                or not 0 <= s["contact_clips"] <= common <= s["steps"]
                or (not common and s["steps"])
                or not isinstance(s["paired"], list)
                or len(s["paired"]) != (2 if common else 0)
                or not all(_valid(v, s["contact_clips"]) for v in s["paired"])
            ):
                raise ValueError("Invalid common-success evidence for one seed")
            for j, measures in enumerate(s["paired"]):
                row = fixed[pair["methods"][j], s["seed"]]
                _check_totals(s, row, measures)


def _assess(pair, record, fixed, speed, reverse):
    from .report import decisions

    a, b = pair["methods"]
    if reverse:
        a, b = b, a
    trials = []
    for i, measurements in enumerate(record["seeds"]):
        seed = measurements["seed"]
        left, right = fixed[a, seed], fixed[b, seed]
        profiles = {p: _counts(pair["profiles"][p]["failures"], i, reverse) for p in PROFILES}
        sides = measurements["paired"]
        profiles["nominal"]["paired"] = (
            dict(zip(("baseline", "candidate"), reversed(sides) if reverse else sides, strict=True))
            if sides
            else {}
        )
        n = right["count"]
        wins = improvements(profiles, n, speed[left["run"]], speed[right["run"]])
        issues = regression(profiles, n)
        if right["p99_ms"] >= RULES["latency_limit_ms"]:
            issues.append("p99_ms")
        trials.append({"seed": seed, "failed": right["failed"], "improved": wins, "regressions": issues})
    return decisions(trials)


def evaluate(data, rows, clocks):
    """Use the same thresholds, timing resolution and latency checks as the fixed baseline."""
    fixed = {(r["method"], r["seed"]): r for r in rows}
    speed = {r["run"]: r for r in clocks}
    return [
        [_assess(pair, record, fixed, speed, reverse) for reverse in (False, True)]
        for pair, record in zip(data["method_pairs"], data["decision_inputs"], strict=True)
    ]


def attach(panel, comparisons):
    data = panel["conditions"]
    if "decision_inputs" not in data:
        return
    results = evaluate(data, panel["fixed"], panel["speed"])
    # A report with a chosen baseline also contains independent paired
    # measurements. Require agreement on the formal seeds.
    for record, both in zip(data["decision_inputs"], results, strict=True):
        if panel["baseline"] not in record["methods"]:
            continue
        index = record["methods"].index(panel["baseline"])
        candidate = record["methods"][1 - index]
        published = {s["seed"]: s for s in comparisons.get(candidate, {}).get("seeds", [])}
        for expected, sample in zip(both[index]["seeds"], record["seeds"], strict=True):
            trial = published.get(expected["seed"])
            if not trial or any(trial.get(k) != v for k, v in expected.items()):
                raise ValueError("Decision differs from the independently measured baseline in paired.json")
            nominal = trial["profiles"]["nominal"]
            if nominal["common_success"] != sample["common_success"]:
                raise ValueError("Different shared outcomes in paired.json")
            for i, metrics in enumerate(sample["paired"]):
                stored = nominal["paired"]["baseline" if i == index else "candidate"]
                if any(stored[k] != sample[k] for k in ("steps", "contact_clips")) or any(
                    stored[k] != v for k, v in metrics.items()
                ):
                    raise ValueError("Different shared measurements in paired.json")
    panel["pair_checks"] = results
