"""Fixed duration and starting-height groups for matched full-library replays."""

from copy import deepcopy

import numpy as np
import pytest

from mimicplayground import recipe_strata as strata


def test_interval_endpoints_use_control_steps_and_float32_reference_heights():
    steps = np.asarray([1, 249, 250, 499, 500, 999, 1000, 2000])
    z = np.asarray([0.1, 0.549, 0.55, 0.749, 0.75, 0.85, 0.851, 1.0], dtype=np.float32)
    assert strata.assign(steps, z).tolist() == [0, 0, 5, 5, 10, 10, 15, 15]
    for bad in (float("inf"), float("nan")):
        with pytest.raises(ValueError):
            strata.assign(steps, np.full(len(z), bad))


def test_selection_must_cover_the_exact_store_and_fixture(tmp_path, monkeypatch):
    info = {
        "scope": "bones129k",
        "states": "a",
        "fixture_sha256": "b",
        "init": "p_init",
        "revision": "c",
        "protocol": "d",
    }
    states = np.zeros((1610, 76), np.float32)
    states[[0, 11, 412], 2] = [0.53, 0.80, 0.86]
    np.save(tmp_path / "states.npy", states)
    bounds = [(0, 0, 11, None), (1, 11, 412, None), (2, 412, 1610, None)]
    monkeypatch.setattr(strata, "selection", lambda root, split, raw: (info, bounds))
    manifest = info | {"clips": 3}
    assert strata.groups(tmp_path, manifest).tolist() == [0, 6, 15]
    for key in info:
        with pytest.raises(ValueError):
            strata.groups(tmp_path, manifest | {key: "wrong"})
    bounds.reverse()
    with pytest.raises(ValueError):
        strata.groups(tmp_path, manifest)


def test_strata_count_common_successes_only_and_check_all_margins():
    groups = np.asarray([0, 0, 0, 6, 6, 10, 11])
    eligible = np.asarray([False, True, True, True, True, True, False])
    a = np.asarray([-10, -7, 2, -4, 5, 9, 7])
    b = np.asarray([8, -5, 1, -7, 6, 7, 6])
    table = strata.summarize(groups, eligible, np.maximum(a, b), np.minimum(a, b))
    assert table["under5"]["low"] == [3, 2, 1, 0]
    assert table["5to10"]["reference"] == [2, 2, 0, 1]
    assert table["10to20"]["above"] == [1, 0, 0, 0]
    assert table["20plus"]["middle"] == [0, 0, 0, 0]
    totals = strata.verify(table, 7, 5, [1, 2])
    assert sum(totals) == 7
    view = strata.margins(table)
    assert view["duration"] == [[3, 2, 1, 0], [2, 2, 0, 1], [2, 1, 0, 1], [0, 0, 0, 0]]
    assert view["height"] == [[3, 2, 1, 0], [0, 0, 0, 0], [3, 3, 0, 2], [1, 0, 0, 0]]
    for wrong in ([3, 2, 2, 0], [3, 2, 2, 1], [3, 4, 0, 0], [3, True, 1, 0], [3, 2, -1, 0]):
        broken = deepcopy(table)
        broken["under5"]["low"] = wrong
        with pytest.raises(ValueError):
            strata.verify(broken, 7, 5, [1, 2])
    with pytest.raises(ValueError):
        strata.verify(table | {"raw": []}, 7, 5, [1, 2])
