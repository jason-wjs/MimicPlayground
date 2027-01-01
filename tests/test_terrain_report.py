"""Paired diagnostics use matched motions, seeds and scene instances."""

from copy import deepcopy

import pytest

from mimicplayground.terrain import report
from mimicplayground.terrain.scenes import SCENES


def measurements(n=24):
    decisions = {}
    selected = [{"id": i, "actor": str(i // 2)} for i in range(n)]
    for j, method in enumerate(report.METHODS):
        rows = []
        for key in SCENES:
            for i in range(n):
                passed = i != 0 if key == "flat" else i != 1
                rows.append(
                    {
                        "scene": key,
                        "id": i,
                        "passed": passed,
                        "reason": "pass" if passed else "no_progress",
                        "survived": True,
                        "interacted": None if key == "flat" else True,
                        "stable": True,
                        "route_progress": 1.0,
                        "crossed": True,
                        "body_contact": False,
                        "off_route": False,
                        "wall_hit": False,
                        "supported": 1,
                        "stances": 2,
                        "loaded_foot_frames": 4,
                        "load_n_sum": 100,
                        "slip_cm_s": 2,
                        "mpjpe_mm": j + 10 if passed and i > 0 else 9999,
                        "upper_mm": 12,
                        "lower_mm": 30,
                        "joint_mae_deg": 4,
                    }
                )
        decisions[(method, 1)] = rows
    return selected, decisions


def test_paired_pilot_keeps_losses_regains_and_shared_quality_separate():
    sel, rows = measurements()
    data = report.summarize(sel, rows, [1])
    cell = data["cells"]["core"]
    method = cell["methods"]["xmimic"]
    assert method["n"] == 24 * 8
    assert method["passed"] == 23 * 8
    assert method["paired"]["lost"] == method["paired"]["gained"] == 8
    assert method["paired"]["drop_given_flat"] == pytest.approx(1 / 23)
    assert method["paired"]["net_loss"] == 0
    assert method["support_rate"] == 0.5
    assert method["slip_cm_s"] == 2
    assert method["failures"] == {"no_progress": 8}
    assert cell["shared"]["motions"] == 22 and cell["shared"]["pairs"] == 22 * 8
    assert cell["shared"]["means"]["xmimic"]["mpjpe_mm"] == 10
    assert data["cells"]["probe"]["methods"]["xmimic"]["n"] == 24 * 4
    assert data == report.summarize(sel, rows, [1])


def test_sparse_common_support_and_zero_load_have_no_synthetic_perfect_score():
    sel, rows = measurements(8)
    for r in rows["xmimic", 1]:
        r.update(supported=0, stances=0, load_n_sum=0, slip_cm_s=None)
    cell = report.summarize(sel, rows, [1])["cells"]["down-2"]
    assert cell["shared"]["means"] is None
    assert cell["methods"]["xmimic"]["support_rate"] is None
    assert cell["methods"]["xmimic"]["slip_cm_s"] is None


def test_panel_demands_all_matched_methods_and_exact_scene_motion_pairs():
    sel, rows = measurements()
    with pytest.raises(ValueError, match="complete"):
        report.summarize(sel, rows, [1, 2, 3])
    with pytest.raises(ValueError, match="seed"):
        report.summarize(sel, rows, [2])
    modified = deepcopy(rows)
    modified["xmimic", 1][0]["id"] = 1
    with pytest.raises(ValueError, match="motion"):
        report.summarize(sel, modified, [1])


def test_curve_rejects_other_training_runs_and_duplicate_saves():
    identity = {
        "run_sha256": "a",
        "ledger_sha256": "b",
        "final_policy_sha256": "last",
        "method": "xmimic",
        "seed": 1,
        "training": ["v1"],
        "interface": "standard",
    }
    rows = {
        t: [dict(identity, cutoff_s=t, seconds=t - 3, policy_sha256=str(t) if t != 1800 else "last")]
        for t in (600, 1200, 1800)
    }
    report.check_slices(rows)
    for key, value in [
        ("run_sha256", "c"),
        ("ledger_sha256", "c"),
        ("final_policy_sha256", "c"),
        ("interface", "pose"),
        ("policy_sha256", "last"),
        ("seconds", 599),
    ]:
        bad = deepcopy(rows)
        bad[1200][0][key] = value
        with pytest.raises(ValueError):
            report.check_slices(bad)


def test_matched_changes_keep_both_directions_and_pair_clusters():
    sel, rows = measurements()
    start = report.outcomes(sel, rows, [1])
    end = start.copy()
    end[0, :, 1:9, 1] = True
    end[0, :, 1:9, 2] = False
    delta = report.changes(sel, start, end)
    assert delta["core"]["xmimic"]["gained"] == 8
    assert delta["core"]["xmimic"]["lost"] == 8
    assert delta["core"]["xmimic"]["change"] == 0
    assert delta["flat"]["xmimic"]["lost"] == 0
