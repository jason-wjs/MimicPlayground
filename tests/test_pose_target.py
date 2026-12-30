"""Only measured shared completions enter the hypothetical P95 calculation."""

from itertools import combinations

import numpy as np
import pytest

from tools import pose_target


def minimum_by_enumeration(x, selected, limit):
    best = None
    ids = np.flatnonzero(selected).tolist()
    for k in range(len(ids) + 1):
        for subset in combinations(ids, k):
            values = x.copy()
            values[list(subset)] = 0
            if np.percentile(values, 95) <= limit:
                best = k
                break
        if best is not None:
            break
    return best


@pytest.mark.parametrize("mask", [0, 1, 5, 11, 16, 27, 31])
@pytest.mark.parametrize("target", [0.0, 3.1, 4.0, 6.45, 6.5, 7.9, 8.0, 10.5])
def test_minimum_edits_and_first_passing_uniform_shift_match_exhaustive_search(mask, target):
    x = np.array([8.0, 0.0, 6.5, 3.0, 8.0])
    party = np.array([6.1, 0.9, 7.0, 0.0, 4.2])
    selected = np.array([bool(mask & 1 << i) for i in range(len(x))])
    original = x.copy()
    data = pose_target.group(x, party, selected, target)
    expected = minimum_by_enumeration(x, selected, target)
    translations = [float(np.percentile(np.maximum(0, x - selected * (k / 10)), 95)) for k in range(81)]
    shift = next((i for i, p in enumerate(translations) if p <= target), None)
    if expected is None:
        assert data["minimum"] is None and data["uniform"] is None
    else:
        assert data["minimum"]["amount"] == expected
        assert data["uniform"]["amount"] == shift
        assert data["uniform"]["p95_mm"] == translations[shift]
        assert data["uniform"]["previous_mm"] == (None if not shift else translations[shift - 1])
    assert data["selected"] == selected.sum()
    assert data["best_pair_mm"] == np.percentile(np.where(selected, np.minimum(party, x), x), 95)
    assert data["zero_mm"] == np.percentile(np.where(selected, 0, x), 95)
    assert data["shifts_mm"] == [np.percentile(np.maximum(0, x - selected * v), 95) for v in (1, 2, 5, 10)]
    np.testing.assert_equal(x, original)


def test_seed_specific_masks_include_motions_that_another_seed_failed():
    failed = np.zeros((3, 2, 21), dtype=bool)
    failed[0, 1, 0] = True
    failed[1, 1, 1] = True
    values = np.ones(failed.shape, dtype=float)
    values[:, 0, :2] = 1000
    groups = np.array([4, 9, *([2] * 19)])
    result = pose_target.measure(failed, values, groups)
    assert [r["common"] for r in result] == [20, 20, 21]
    assert [r["groups"]["below55"]["selected"] for r in result] == [0, 1, 1]
    assert [r["groups"]["below75"]["selected"] for r in result] == [1, 1, 2]
    assert [r["groups"]["all"]["selected"] for r in result] == [20, 20, 21]
    for row in result:
        assert row["limit_mm"] == 1.05
        assert row["groups"]["below75"]["best_pair_mm"] == 1.0
        assert row["groups"]["below75"]["minimum"]["amount"] == 1
    assert result[0]["groups"]["below55"]["uniform"] is None
    assert result[-1]["groups"]["below55"]["uniform"] is not None


def test_target_equality_is_a_pass_without_rounding():
    x = np.array([1.0, 4.0, 8.0])
    q = float(np.percentile(x, 95))
    for target, k in [(q, 0), (np.nextafter(q, 0), 1)]:
        row = pose_target.group(x, x, np.ones(3, dtype=bool), target)
        assert row["minimum"]["amount"] == k
        assert row["uniform"]["amount"] == k


def test_target_cli_reports_each_seed_denominator_without_using_the_pooled_field(
    tmp_path, monkeypatch, capsys
):
    import json
    import sys

    from tools import pose_tail

    output = tmp_path / "study.json"
    trial = {"recipe": "budget30", "rows": [{"common": 20}, {"common": 22}, {"common": 25}]}

    def collect(*args, target):
        assert target
        return trial

    monkeypatch.setattr(pose_tail, "collect", collect)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pose_tail",
            "--report",
            "report.json",
            "--store",
            "store",
            "--candidate",
            "xmimic",
            "--pair",
            "a",
            "b",
            "--out",
            str(output),
            "--target",
        ],
    )
    pose_tail.main()
    assert json.loads(output.read_text()) == trial
    assert json.loads(capsys.readouterr().out) == {"recipe": "budget30", "paired_completions": [20, 22, 25]}
