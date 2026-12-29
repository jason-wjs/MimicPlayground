import numpy as np
import pytest

from mimicplayground import recipe_draws as draws


def test_adversarial_trimming_bounds_match_removing_every_possible_pair():
    table = [[3, 12, 0], [2, 0, 1], [1, 0, 1]]
    # Scores are case minus control, in {-1, 0, 1}. Pair types (Y,Y)
    # and (N,N) cannot influence their sign whichever pair is removed.
    assert draws.difference_bounds(table, 0) == pytest.approx([7 / 20, 11 / 20])
    assert draws.difference_bounds(table, 1) == pytest.approx([6 / 19, 12 / 19])
    assert draws.difference_bounds(table, 10) == pytest.approx([-3 / 10, 1])
    assert draws.difference_bounds([[0, 2, 0], [0] * 3, [0] * 3], 1) == [1, 1]
    assert draws.difference_bounds([[0] * 3, [0] * 3, [0, 0, 2]], 1) == [-1, 1]
    for n in (-1, 0.5, 20):
        with pytest.raises(ValueError):
            draws.difference_bounds(table, n)


def test_matching_uses_only_shared_successes_in_same_stratum_without_replacement():
    # Cases 0 and 1. Clip 2 failed a single policy, 3 is just below the bin.
    # Of the equally close clips in length, 4 is farther in height.
    # 5 and 6 are identical, so 5 goes to the earlier case.
    steps = np.array([250, 251, 250, 249, 251, 251, 251, 252, 250])
    z = np.array([0.75, 0.76, 0.75, 0.75, 0.80, 0.76, 0.76, 0.75, 0.74])
    errors = np.zeros((6, len(z)))
    errors[1::2, :3] = 5
    errors[5, 2] = np.nan
    errors[1::2, 5] = [8, 8, 4.9999]
    pairs = draws.match(steps, z, errors)
    np.testing.assert_array_equal(pairs, [[0, 5], [1, 6]])
    info = draws.balance(pairs, steps, z)
    assert info["steps"]["max"] == 1
    assert info["steps"]["median"] == 0.5
    assert info["height_mm"]["max"] == pytest.approx(10)
    assert info["pairs"] == 2


def test_stop_on_missing_control_or_case():
    steps = np.array([225, 250])
    errors = np.zeros((6, 2))
    with pytest.raises(ValueError, match="case"):
        draws.match(steps, np.ones(2), errors)
    errors[1::2, 0] = 5
    with pytest.raises(ValueError, match="control"):
        draws.match(steps, np.ones(2), errors)


def test_difference_direction_threshold_and_failed_positive_are_unambiguous():
    errors = np.full((6, 4), 10.0)
    errors[1::2] += [5, 5, 9, -8]
    errors[3, 1] -= 0.0001
    errors[0, 2] = np.nan
    assert "".join(draws.outcome(errors)) == "YNUN"
    with pytest.raises(ValueError):
        draws.outcome(errors[:-1])
    errors[0, 3] = np.inf
    with pytest.raises(ValueError):
        draws.outcome(errors)


def test_three_draw_bounds_and_directional_paired_counts():
    # Cases YYN, NYU, NNU, YYY. Controls NNY, UUU, YYU, YUN.
    patterns = ["YYN", "NNY", "NYU", "UUU", "NNU", "YYU", "YYY", "YUN"]
    array = np.array([list(pattern) for pattern in patterns]).T
    result = draws.frequencies(array)
    cases, controls = result["cases"], result["controls"]
    assert cases["certain"] == 2 and cases["possible"] == 3
    assert cases["complete"] == 2 and controls["complete"] == 1
    assert controls["certain"] == 1 and controls["possible"] == 3
    assert cases["per_draw"][0] == {"Y": 2, "N": 2, "U": 0}
    assert cases["patterns"] == {"YYN": 1, "NYU": 1, "NNU": 1, "YYY": 1}
    assert result["paired"] == [[0, 1, 1], [1, 0, 0], [0, 0, 1]]
    for bad in (array[:, :-1], array[:2], np.full_like(array, "X")):
        with pytest.raises(ValueError):
            draws.frequencies(bad)


def test_draw_zero_reports_classification_drift_without_reselecting():
    original = np.zeros((6, 4))
    original[1::2, ::2] += 5
    fresh = original.copy()
    fresh[5, 0] -= 0.1
    fresh[4, 1] = np.nan
    fresh[1::2, 3] += 5
    result = draws.repeat_check(original, fresh)
    assert result["failures"] == [0, 0, 0, 0, 1, 0]
    assert result["classifications"] == [[1, 1, 0], [1, 0, 1]]
    assert result["exact"] == 19
    assert result["max_abs_mm"] == 5
