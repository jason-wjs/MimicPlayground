"""Verify the nominal P95 comparison before matching exceedances across training seeds."""

import json
from copy import deepcopy

import numpy as np
import pytest

from tools import pose_tail


@pytest.fixture
def example():
    # Seed × (candidate, baseline) × motion. Equality stays below the threshold.
    failed = np.zeros((3, 2, 7), bool)
    failed[1, 1, 5] = failed[2, 0, 6] = True
    values = np.array(
        [
            [[28, 26, 25, 31, 24, 29, 27], [25, 24, 25, 31, 24, 25, 25]],
            [[28, 25, 26, 25, 24, 29, 27], [25, 26, 25, 31, 24, 25, 25]],
            [[28, 26, 25, 31, 24, 29, 27], [25, 24, 25, 31, 24, 25, 25]],
        ],
        dtype=float,
    )
    groups = np.array([0, 0, 1, 2, 2, 3, 4])
    seeds = []
    for i in range(3):
        matched = ~failed[i].any(axis=0)
        x, p = np.percentile(values[i][:, matched], 95, axis=1)
        pair = {"candidate": {"p95_mpjpe_mm": float(x)}, "baseline": {"p95_mpjpe_mm": float(p)}}
        seeds.append(
            {"seed": i + 1, "profiles": {"nominal": {"common_success": int(matched.sum()), "paired": pair}}}
        )
    return failed, values, groups, seeds


def test_keep_each_seed_pair_for_p95_then_compare_on_the_six_policy_intersection(example):
    data = pose_tail.measure(*example)
    assert [p["common"] for p in data["pairs"]] == [7, 6, 6]
    assert (data["common"], data["clips"]) == (5, 7)
    # Groups are duration-major. A value from each seed is kept in seed order.
    assert data["fixed25"] == [
        [0, 1, 1, 1, 1],
        [0, 1, 2, 1, 1],
        [1, 0, 1, 0, 1],
        [2, 0, 0, 0, 1],
        [2, 3, 2, 3, 1],
    ]
    assert data["p95"] == [[0, 0, 0, 0, 2], [1, 0, 0, 0, 1], [2, 0, 0, 0, 1], [2, 3, 2, 3, 1]]
    assert json.loads(json.dumps(data, allow_nan=False)) == data


@pytest.mark.parametrize("case", ["seed", "count", "candidate", "baseline", "broken", "group", "empty"])
def test_wrong_pairs_fail_before_the_pooled_analysis(example, case):
    failed, values, groups, seeds = deepcopy(example)
    row = seeds[1]["profiles"]["nominal"]
    if case == "seed":
        seeds[1]["seed"] = 1
    if case == "count":
        row["common_success"] -= 1
    if case in ("candidate", "baseline"):
        row["paired"][case]["p95_mpjpe_mm"] += 0.00001
    if case == "broken":
        values[1, 1, 0] = np.nan
    if case == "group":
        groups[-1] = 16
    if case == "empty":
        failed[1] = True
    with pytest.raises(ValueError):
        pose_tail.measure(failed, values, groups, seeds)


def test_release_is_matched_to_the_private_run_order_and_the_two_public_denominators(
    tmp_path, monkeypatch, example
):
    failed, values, groups, seeds = example
    pair = {"methods": ["p", "x"], "profiles": {"nominal": {"failures": [[5]]}}}
    group = {
        "cohort": "comparison",
        "baseline": "p",
        "recipe": "budget30",
        "scope": "bones129k",
        "conditions": {"method_pairs": [pair]},
    }
    monkeypatch.setattr(pose_tail.dashboard, "load_group", lambda *a, **kw: group)
    runs, policies, measurements = [], [], {}
    for s in range(3):
        for k, m in enumerate(("x", "p")):
            run = tmp_path / f"{m}-{s}"
            run.mkdir()
            name = f"weights-{s}-{m}"
            proof = {"file": name, "sha256": name}
            (run / "checkpoints.json").write_text(json.dumps([proof]))
            runs.append(run)
            policies.append(({}, {"seed": s + 1}, {"checkpoint_sha256": name}))
            measurements[run / "eval" / name / "final"] = None, failed[s, k], values[s, k, :, None]

    def resolve(_, keys):
        assert keys == [("bones129k", m, "budget30", i) for i in (1, 2, 3) for m in ("x", "p")]
        return policies, "b" * 64, []

    monkeypatch.setattr(pose_tail.final_pairs, "resolve", resolve)
    monkeypatch.setattr(
        pose_tail.nominal_progress, "selection", lambda *a: ({}, [(i, 0, 2, None) for i in range(7)])
    )
    monkeypatch.setattr(pose_tail, "checked_replay", lambda path, *args: measurements[path])
    monkeypatch.setattr(pose_tail.recipe_strata, "groups", lambda *a: groups)
    report = tmp_path / "comparison.json"
    report.with_suffix("").mkdir()
    (tmp_path / "comparison/paired.json").write_text(json.dumps({"x": {"seeds": seeds}}))
    data = pose_tail.collect(report, tmp_path, "x", runs)
    assert data["methods"] == ["x", "p"] and data["common"] == 5
    assert str(tmp_path) not in json.dumps(data)
    with pytest.raises(ValueError, match="checkpoint"):
        pose_tail.collect(report, tmp_path, "x", runs[::-1])
    with pytest.raises(ValueError, match="baseline"):
        pose_tail.collect(report, tmp_path, "p", runs)
    pair["profiles"]["nominal"]["failures"][0][0] = 6
    with pytest.raises(ValueError, match="population"):
        pose_tail.collect(report, tmp_path, "x", runs)
