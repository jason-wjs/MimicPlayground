"""The sensitivity view is tied to the six policy digests and each two-policy population."""

from pathlib import Path

import numpy as np
import pytest

from mimicplayground import dashboard, pose_target_view
from tools import pose_target


@pytest.mark.parametrize(
    "recipe,pairs,counts,cuts,minimum,best,passes",
    [
        (
            "budget30",
            [129297, 129406, 129346],
            [12550, 12655, 12591],
            [45, 43, 49],
            [984, 887, 1070],
            [23.324, 23.415, 23.424],
            [True] * 3,
        ),
        (
            "official",
            [129383, 129246, 129342],
            [12647, 12514, 12595],
            [97, 127, 109],
            [2260, 2960, 2603],
            [26.579, 26.675, 26.614],
            [True, False, False],
        ),
    ],
)
def test_report_keeps_the_pair_population_and_checks_the_limit_by_seed(
    recipe, pairs, counts, cuts, minimum, best, passes
):
    report = Path(__file__).resolve().parents[1] / "benchmarks" / f"{recipe}_g1_v1" / "comparison.json"
    panel = dashboard.load_group(report)
    rows = panel["pose_target"]
    assert [r["common"] for r in rows] == pairs
    assert min(pairs) > panel["pose_tail"]["common"]
    for i, row in enumerate(rows):
        limit = row["limit_mm"]
        assert limit == 1.05 * panel["pose_tail"]["p95_mm"][i][1]
        g = row["groups"]["below75"]
        assert g["selected"] == counts[i]
        assert g["uniform"]["amount"] == cuts[i]
        assert g["uniform"]["p95_mm"] <= limit < g["uniform"]["previous_mm"]
        assert g["minimum"]["amount"] == minimum[i]
        assert round(g["best_pair_mm"], 3) == best[i]
        assert (g["best_pair_mm"] <= limit) == passes[i]
        assert (g["shifts_mm"][2] <= limit) == (recipe == "budget30")
        assert g["shifts_mm"][1] > limit


@pytest.fixture
def example():
    n = 40
    values = np.ones((3, 2, n))
    values[:, 1] = 10
    values[:, 0, :5] = [30, 29, 24, 22, 19]
    flags = np.zeros_like(values, dtype=bool)
    groups = np.array([0, 0, 1, 1, 1] + [2] * 35)
    meta = {
        "scope": "bones129k",
        "recipe": "budget30",
        "methods": ["xmimic", "partymimic"],
        "policies_sha256": "a" * 64,
        "diagnostic_only": True,
    }
    x = float(np.percentile(values[0, 0], 95))
    tail = meta | {
        "common": n,
        "pairs": [{"seed": i, "common": n, "p95_mm": [x, 10]} for i in (1, 2, 3)],
        "p95": [[0, 1, 1, 1, 2], [1, 1, 1, 1, 3], [2, 0, 0, 0, 35]],
        "fixed25": [[0, 1, 1, 1, 2], [1, 0, 0, 0, 3], [2, 0, 0, 0, 35]],
    }
    data = meta | {"schema": "g1-pose-target-v1", "rows": pose_target.measure(flags, values, groups)}
    return data, tail


def test_checked_scenarios_show_both_the_preceding_and_first_passing_steps(example):
    data, tail = example
    result = pose_target_view.checked(data, tail)
    assert len(result) == 3
    first = result[0]
    assert first["common"] == 40 and first["limit_mm"] == 10.5
    assert first["groups"]["below55"]["uniform"] is None
    assert first["groups"]["below75"]["uniform"]["previous_mm"] > 10.5


@pytest.mark.parametrize(
    "case",
    [
        "policy",
        "scope",
        "recipe",
        "methods",
        "tag",
        "diagnostic",
        "seeds",
        "seed",
        "cutoff",
        "reference",
        "selected",
        "upper",
        "above",
        "invalid",
        "ordering",
        "slope",
        "negative",
        "zero",
        "minimum",
        "quantity",
        "previous",
        "unreachable",
        "reduction",
        "full",
        "extra",
        "infeasible",
        "unpaired",
        "understate",
    ],
)
def test_mismatched_targets_or_impossible_reductions_rejected(example, case):
    data, tail = example
    seed = data["rows"][1]
    small = seed["groups"]["below55"]
    low = seed["groups"]["below75"]
    if case == "policy":
        data["policies_sha256"] = "f" * 64
    if case == "scope":
        data["scope"] = "full323k"
    if case == "recipe":
        data["recipe"] = "official"
    if case == "methods":
        data["methods"] = list(reversed(data["methods"]))
    if case == "tag":
        data["schema"] = "other"
    if case == "diagnostic":
        data["diagnostic_only"] = False
    if case == "seeds":
        data["rows"].pop()
    if case == "seed":
        seed["seed"] = 1
    if case == "cutoff":
        seed["limit_mm"] += 1e-6
    if case == "reference":
        seed["common"] += 1
    if case == "selected":
        small["selected"] += 1
    if case == "upper":
        low["selected"] -= 1
    if case == "above":
        low["above"] = 6
    if case == "invalid":
        low["shifts_mm"][2] = float("nan")
    if case == "ordering":
        low["shifts_mm"].reverse()
    if case == "slope":
        low["shifts_mm"] = [1.0] * 4
    if case == "negative":
        low["best_pair_mm"] = -1
    if case == "zero":
        low["zero_mm"] = 13.0
    if case == "minimum":
        low["minimum"] = None
    if case == "quantity":
        low["uniform"]["amount"] = 1
    if case == "previous":
        low["uniform"]["previous_mm"] = 10.5
    if case == "unreachable":
        small["minimum"] = low["minimum"]
    if case == "reduction":
        low["uniform"]["p95_mm"] = 11.0
    if case == "full":
        seed["groups"]["all"]["zero_mm"] = 0.001
    if case == "extra":
        seed["groups"]["all"]["minimum"]["amount"] = 999
    if case == "infeasible":
        seed["groups"]["all"]["minimum"]["amount"] = 1
    if case == "unpaired":
        low["best_pair_mm"] = 12.0
        seed["groups"]["all"]["best_pair_mm"] = 12.0
    if case == "understate":
        seed["groups"]["all"]["above"] = 0
        small["above"] = low["above"] = 0
    with pytest.raises(ValueError):
        pose_target_view.checked(data, tail)
