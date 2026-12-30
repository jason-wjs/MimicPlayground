"""Compare movements in pose error only after intersecting both trackers' successful rollouts."""

import json
import sys

import numpy as np
import pytest

from mimicplayground import final_pairs
from mimicplayground.compare import IDENTITY, read
from mimicplayground.evaluate import save
from tools import shared_gains


def example():
    # Tracker, seed, checkpoint, motion, metric.
    failed = np.zeros((2, 3, 2, 10), dtype=bool)
    errors = np.full((*failed.shape, 2), 20.0)
    errors[0, :, 1, :, 0] += [-5, -2, -1, 0, 1, 2, 5, -9, 1, -6]
    errors[1, :, 1, :, 0] += [-1, -5, 2, 0, -1, 5, 2, -7, 1, -6]
    # One seed falls short of a threshold or reverses direction.
    errors[0, 2, 1, 7, 0] = 18.9
    errors[1, 0, 1, 8, 0] = 19.9
    errors[0, :, 1, :, 1] = 4
    errors[1, :, 1, :, 1] = 7
    failed[1, 2, 1, -1] = True
    errors[:, :, :, -1, :] = 1_000_000
    return failed, errors


def test_joint_bins_record_the_weakest_change_in_all_three_seeds():
    data = shared_gains.summarize(*example())
    assert data["clips"] == 10 and data["common"] == 9
    table = np.asarray(data["bins"])
    assert table.shape == (7, 7) and table.sum() == 9
    for i, j, count in [
        (0, 2, 1),
        (1, 0, 1),
        (2, 5, 1),
        (3, 3, 1),
        (4, 2, 1),
        (5, 6, 1),
        (6, 5, 1),
        (2, 0, 1),
        (4, 3, 1),
    ]:
        assert table[i, j] == count
    assert data["means"][0]["root_xy_cm"] == [[20, 4]] * 3
    assert data["means"][1]["root_xy_cm"] == [[20, 7]] * 3
    for row in data["means"]:
        assert all(first == 20 and last < 25 for first, last in row["mpjpe_mm"])
    assert json.loads(json.dumps(data, allow_nan=False)) == data


def test_conditioning_keeps_all_motion_counts_and_both_axes_in_every_bin():
    groups = np.array([0, 0, 2, 2, 4, 8, 9, 15, 15, 3])
    raw = shared_gains.summarize(*example(), groups)
    rows = raw["duration_height"]
    assert len(rows) == 16 and sum(r["clips"] for r in rows) == 10
    assert sum(np.asarray(r["bins"]) for r in rows).tolist() == raw["bins"]
    assert rows[0]["bins"][0][2] == rows[0]["bins"][1][0] == 1
    assert rows[15]["bins"][2][0] == rows[15]["bins"][4][3] == 1
    assert rows[3]["clips"] == 1 and np.sum(rows[3]["bins"]) == 0
    assert rows[1]["clips"] == 0 and np.sum(rows[1]["bins"]) == 0
    for bad in (groups[:-1], -groups, groups + 1, groups.astype(float)):
        with pytest.raises(ValueError, match="indices"):
            shared_gains.summarize(*example(), bad)


def test_reversing_tracker_order_transposes_the_counts():
    failed, errors = example()
    ab = shared_gains.summarize(failed, errors)
    ba = shared_gains.summarize(failed[::-1], errors[::-1])
    assert ba["bins"] == np.asarray(ab["bins"]).T.tolist()
    assert ab["means"] == ba["means"][::-1]


def test_a_motion_lost_by_any_final_policy_is_removed_from_both_sets_of_errors():
    failed, errors = example()
    failed[0, 1, 1, :] = True
    result = shared_gains.summarize(failed, errors)
    assert result["common"] == np.sum(result["bins"]) == 0
    assert result["means"] is None


def test_only_a_certified_complete_initial_pass_qualifies():
    failed, errors = example()
    failed[1, 2, 0, 0] = True
    with pytest.raises(ValueError, match="first"):
        shared_gains.summarize(failed, errors)


@pytest.fixture
def replays(tmp_path, monkeypatch):
    group = {"scope": "bones129k", "recipe": "budget30"}
    identity = dict.fromkeys(IDENTITY, "runtime")
    manifest = dict.fromkeys(final_pairs.ENVIRONMENT, "runtime")
    manifest.update(group, clips=10, runs={}, first_passes={})
    failed, errors = example()
    roots, loaded, points = [], {}, {}
    for m, name in enumerate(("first", "second")):
        for seed in (3, 1, 2):
            run = tmp_path / f"private-{name}-{seed}"
            run.mkdir()
            roots.append(run)
            info = dict(group, method=name, seed=seed)
            save(run / "run.json", dict(info, commit="abc", adapter_sha256="3" * 64))
            key = name + str(seed)
            points[group["scope"], name, group["recipe"], seed] = (
                manifest,
                dict(info, run=key, count=10, seconds=22, failed=int(failed[m, seed - 1, 1].sum())),
            )
            checkpoints = []
            for t, stage in enumerate(("nominal", "final")):
                proof = {
                    "checkpoint_sha256": str(4 + t) * 64,
                    "policy_sha256": str(6 + t) * 64,
                    "seconds": 11 * (1 + t),
                    "stage": stage,
                }
                checkpoints.append(
                    {"sha256": proof["checkpoint_sha256"], "file": str(t), "seconds": proof["seconds"]}
                )
                if t:
                    manifest["runs"][key] = dict(proof, upstream="abc", adapter_sha256="3" * 64)
                else:
                    manifest["first_passes"][key] = proof
                loaded[run / "eval" / str(t) / stage] = (
                    dict(method=name, recipe=group["recipe"], seed=seed, save=1 + t, saves=2, **proof),
                    identity,
                    failed[m, seed - 1, t],
                    errors[m, seed - 1, t],
                )
            save(run / "checkpoints.json", checkpoints)

    def load_group(report, ranked):
        ranked.update(points)
        return group

    monkeypatch.setattr(shared_gains.dashboard, "load_group", load_group)
    monkeypatch.setattr(
        shared_gains.nominal_progress,
        "selection",
        lambda *_: (identity, [(i, 0, 5, None) for i in range(10)]),
    )
    monkeypatch.setattr(shared_gains.nominal_progress, "_load", lambda path, *_: loaded[path])
    return roots, manifest


def test_by_start_matches_the_same_ranked_library(replays, tmp_path, monkeypatch):
    roots, manifest = replays
    path = tmp_path / "cells.json"

    def groups(store, reference):
        assert store == tmp_path and reference is manifest
        return np.zeros(10, int)

    monkeypatch.setattr(shared_gains.recipe_strata, "groups", groups)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gains",
            "--by-start",
            "--store",
            str(tmp_path),
            "--report",
            "report",
            "--out",
            str(path),
            *map(str, roots),
        ],
    )
    shared_gains.main()
    row = read(path)
    assert row.pop("duration_height")[0] == {"clips": 10, "bins": row["bins"]}
    assert row == shared_gains.collect("report", tmp_path, roots)


def test_private_measurements_are_sorted_by_seed_and_leak_no_paths(replays, tmp_path, monkeypatch):
    roots, _ = replays
    out = tmp_path / "evidence.json"
    monkeypatch.setattr(
        sys, "argv", ["gains", "--store", "store", "--report", "report", "--out", str(out), *map(str, roots)]
    )
    shared_gains.main()
    data = read(out)
    assert data["methods"] == ["first", "second"]
    assert data["bins"] == shared_gains.summarize(*example())["bins"]
    assert len(data["policies_sha256"]) == 64 and data["diagnostic_only"]
    for series in data["series"]:
        assert [r[0]["seed"] for r in series] == [1, 2, 3]
    assert "private-" not in out.read_text()
    with pytest.raises(FileExistsError):
        shared_gains.main()


@pytest.mark.parametrize(
    "problem",
    [
        "duplicate",
        "missing",
        "no pass",
        "different time",
        "different first policy",
        "different adapter",
        "different last checkpoint",
    ],
)
def test_cannot_join_incomplete_or_inconsistent_evidence(replays, problem):
    roots, manifest = replays
    early = manifest["first_passes"]["first3"]
    final = manifest["runs"]["first3"]
    if problem == "duplicate":
        roots[-1] = roots[0]
    elif problem == "missing":
        roots.pop()
    elif problem == "no pass":
        manifest["first_passes"].clear()
    elif problem == "different time":
        early["seconds"] = 12
    elif problem == "different first policy":
        early["policy_sha256"] = "9" * 64
    elif problem == "different adapter":
        final["adapter_sha256"] = "8" * 64
    else:
        final["checkpoint_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        shared_gains.collect(None, None, roots)
