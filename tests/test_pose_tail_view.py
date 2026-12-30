"""A motion must exceed one common threshold with the same policy pair."""

from copy import deepcopy
from pathlib import Path

import pytest

from mimicplayground import dashboard, pose_tail_view

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"


@pytest.mark.parametrize(
    "recipe,n,repeat,fixed,low",
    [
        ("budget30", 129124, [[3758, 3123, 2684], [2414, 1445, 792], [5177, 4677, 4283]], 2936, 2146),
        ("official", 129071, [[6132, 4309, 3254], [1480, 654, 265], [6071, 5396, 4841]], 4385, 2491),
    ],
)
def test_pose_diagnostics_match_the_three_published_policy_pairs(recipe, n, repeat, fixed, low):
    report = ROOT / f"{recipe}_g1_v1" / "comparison.json"
    ranked = {}
    group = dashboard.load_group(report, ranked=ranked)
    data = group["pose_tail"]
    assert data == dashboard.load_group(report)["pose_tail"]
    assert data["methods"] == ["xmimic", "partymimic"]
    assert data["common"] == n
    assert len(ranked) == 12
    for j, expected in enumerate(repeat, 1):
        assert [sum(sum(r[j][k:]) for r in data["p95"]) for k in range(3)] == expected
    assert sum(sum(r[1][1:]) for r in data["fixed25"]) == fixed
    assert sum(sum(r[1][1:]) for i, r in enumerate(data["p95"]) if i % 4 < 2) == low


@pytest.mark.parametrize(
    "case",
    [
        "digest",
        "common",
        "reference",
        "candidate",
        "pair",
        "seed",
        "recipe",
        "baseline",
        "method",
        "clips",
        "cohort",
        "count",
        "missing",
    ],
)
def test_pose_diagnostics_reject_a_different_source_or_pair(case, monkeypatch):
    report = ROOT / "budget30_g1_v1" / "comparison.json"
    original = dashboard.read

    def edited(path):
        data = original(path)
        if path.name != "comparison-pose-tail.json":
            return data
        if case == "digest":
            data["policies_sha256"] = "f" * 64
        if case == "common":
            data["common"] += 1
        if case == "reference":
            data["pairs"][2]["p95_mm"][1] += 1e-6
        if case == "candidate":
            data["pairs"][0]["p95_mm"][0] -= 1e-6
        if case == "pair":
            data["pairs"][1]["common"] += 1
        if case == "seed":
            data["pairs"][0]["seed"] = True
        if case == "recipe":
            data["recipe"] = "official"
        if case == "baseline":
            data["methods"].reverse()
        if case == "method":
            data["methods"][0] = "nablamimic"
        if case == "clips":
            data["clips"] = 129513
        if case == "cohort":
            data["diagnostic_only"] = False
        if case == "count":
            data["pairs"].pop()
        if case == "missing":
            data.pop("pairs")
        return data

    monkeypatch.setattr(dashboard, "read", edited)
    with pytest.raises(ValueError, match="pose tail"):
        dashboard.load_group(report)


@pytest.fixture
def sample():
    return {
        "common": 5,
        "clips": 7,
        "pairs": [
            {"seed": 1, "common": 7, "p95_mm": [30.4, 29.2]},
            {"seed": 2, "common": 6, "p95_mm": [27.75, 29.75]},
            {"seed": 3, "common": 6, "p95_mm": [30.5, 29.5]},
        ],
        "p95": [[0, 0, 0, 0, 2], [1, 0, 0, 0, 1], [2, 0, 0, 0, 1], [2, 3, 2, 3, 1]],
        "fixed25": [[0, 1, 1, 1, 1], [0, 1, 2, 1, 1], [1, 0, 1, 0, 1], [2, 0, 0, 0, 1], [2, 3, 2, 3, 1]],
    }


def test_counts_are_per_outcome_per_motion_and_keep_the_reference_pair(sample):
    data = pose_tail_view.counts(sample)
    assert data["p95"][2] == [2, [0, 0, 0], [1, 0, 0], [0, 1, 0]]
    assert data["fixed25"][0] == [2, [0, 1, 1], [1, 0, 0], [0, 0, 0]]
    assert data["fixed25"][1] == [1, [1, 0, 0], [0, 0, 0], [0, 0, 0]]
    assert data["fixed25"][3:] == [[0, [0, 0, 0], [0, 0, 0], [0, 0, 0]]] * 13


@pytest.mark.parametrize(
    "change",
    [
        "order",
        "duplicate",
        "invalid",
        "negative",
        "float",
        "totals",
        "bands",
        "impossible",
        "direction",
        "bounds",
    ],
)
def test_mismatched_paired_histograms_fail_closed(sample, change):
    data = deepcopy(sample)
    a, b = data["p95"], data["fixed25"]
    if change == "order":
        a.reverse()
    if change == "duplicate":
        a[0][4] = 1
        a.insert(1, a[0].copy())
    if change == "invalid":
        a[1][2] = 4
    if change == "negative":
        a[1][4] = -1
    if change == "float":
        a[0][0] = 0.0
    if change == "totals":
        b[0][4] += 1
    if change == "bands":
        b[2][0] = 0
    if change == "impossible":
        a[0][1] = 3
    if change == "direction":
        b[-1][1] = 0
    if change == "bounds":
        b[-1][0] = 16
    with pytest.raises(ValueError, match="tail"):
        pose_tail_view.counts(data)
