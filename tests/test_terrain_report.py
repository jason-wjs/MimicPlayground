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
                        "loaded_foot_frames": 8,
                        "load_n_sum": 200,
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


def test_core_contrasts_control_for_flat_and_keep_matched_discordances():
    from mimicplayground.terrain.release import check_contrasts

    sel, rows = measurements()
    for r in rows["xmimic", 1]:
        if r["scene"] == "flat" and r["id"] == 0:
            r.update(passed=True, reason="pass")
        if r["scene"] in ("down-1", "up-2") and r["id"] == 1:
            r.update(passed=True, reason="pass")
        if r["scene"] == "slope-2" and r["id"] == 0:
            r.update(passed=False, reason="no_progress")
    result = report.summarize(sel, rows, [1])
    pair = result["core_contrasts"][0]
    assert len(result["core_contrasts"]) == 10
    assert (pair["left"], pair["right"]) == report.METHODS[:2]
    assert pair["left_only"] == 2 and pair["right_only"] == 1 and pair["n"] == 192
    assert pair["difference"] == pytest.approx(1 / 192)
    assert pair["seed_differences"]["1"] == pytest.approx(1 / 192)
    assert pair["change_from_flat"] == pytest.approx(1 / 192 - 1 / 24)
    check_contrasts(result)
    for k in ("left_only", "change_from_flat", "difference"):
        tampered = deepcopy(result)
        tampered["core_contrasts"][0][k] += 1
        with pytest.raises(ValueError, match="contrast"):
            check_contrasts(tampered)


def test_contrasts_pair_by_seed_and_resample_only_motion_groups():
    sel, rows = measurements()
    for m in report.METHODS:
        for s in (2, 3):
            rows[m, s] = deepcopy(rows[m, 1])
    for seed, passed in [(2, True), (3, False)]:
        for m, value in [("xmimic", passed), ("mimicnow", not passed)]:
            for r in rows[m, seed]:
                r.update(passed=value, reason="pass" if value else "no_progress")
    pair = report.summarize(sel, rows, [1, 2, 3])["core_contrasts"][0]
    assert pair["left_only"] == pair["right_only"] == 192
    assert pair["seed_differences"] == {"1": 0, "2": 1, "3": -1}
    assert pair["interval"] == pair["change_interval"] == [0, 0]


def test_sparse_common_support_and_zero_load_have_no_synthetic_perfect_score():
    sel, rows = measurements(8)
    for r in rows["xmimic", 1]:
        r.update(supported=0, stances=0, loaded_foot_frames=0, load_n_sum=0, slip_cm_s=None)
    cell = report.summarize(sel, rows, [1])["cells"]["down-2"]
    assert cell["shared"]["means"] is None
    assert cell["methods"]["xmimic"]["support_rate"] is None
    assert cell["methods"]["xmimic"]["slip_cm_s"] is None


def test_pooled_union_cannot_unmask_underpowered_scene_means():
    from mimicplayground.terrain.release import check_cells

    sel, rows = measurements()
    for row in rows["xmimic", 1]:
        if row["scene"] == "up-2" and row["id"] > 11:
            row.update(passed=False, reason="no_progress")
    cells = report.summarize(sel, rows, [1])["cells"]
    shared = cells["up"]["shared"]
    assert shared["means"] is None and shared["motions"] == 22
    assert shared["scene_pairs"] == {"up-1": 22, "up-2": 10}
    assert cells["core"]["shared"]["means"] is None
    check_cells(cells, [1], len(sel))
    shared["means"] = cells["up-1"]["shared"]["means"]
    with pytest.raises(ValueError, match="shared"):
        check_cells(cells, [1], len(sel))


def test_group_quality_weights_scene_levels_equally_and_verifies_contributions():
    from mimicplayground.terrain.release import check_cells

    sel, rows = measurements()
    for row in rows["xmimic", 1]:
        if row["scene"] == "up-2":
            row["mpjpe_mm"] = 40
            if row["id"] > 21:
                row.update(passed=False, reason="no_progress")
    cells = report.summarize(sel, rows, [1])["cells"]
    shared = cells["up"]["shared"]
    assert shared["means"]["xmimic"]["mpjpe_mm"] == 25
    assert shared["scene_pairs"] == {"up-1": 22, "up-2": 20}
    check_cells(cells, [1], len(sel))
    shared["means"]["xmimic"]["mpjpe_mm"] = 24
    with pytest.raises(ValueError, match="shared"):
        check_cells(cells, [1], len(sel))
    shared["means"]["xmimic"]["mpjpe_mm"] = 25
    shared["scene_pairs"]["up-2"] += 1
    with pytest.raises(ValueError, match="shared"):
        check_cells(cells, [1], len(sel))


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
        "flat_summary_sha256": "receipt",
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
        ("flat_summary_sha256", "other"),
        ("final_policy_sha256", "c"),
        ("interface", "pose"),
        ("policy_sha256", "last"),
        ("seconds", 599),
    ]:
        bad = deepcopy(rows)
        bad[1200][0][key] = value
        with pytest.raises(ValueError):
            report.check_slices(bad)
    for group in rows.values():
        p = group[0]
        group.append(dict(p, seed=2, final_policy_sha256="last2", policy_sha256=p["policy_sha256"] + "2"))
    rows[1200].reverse()
    report.check_slices(rows)
    rows[1200][0] = rows[1200][1]
    with pytest.raises(ValueError):
        report.check_slices(rows)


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


@pytest.mark.parametrize(
    "field",
    [
        "passed",
        "net_loss",
        "drop_given_flat",
        "quality",
        "stance",
        "macro",
        "interval",
        "seed",
        "survived",
        "progress",
        "interacted",
        "loads",
    ],
)
def test_public_verifier_detects_inconsistent_denominators_and_paired_counts(field):
    from mimicplayground.terrain.release import check_cells

    sel, rows = measurements()
    cells = report.summarize(sel, rows, [1])["cells"]
    check_cells(cells, [1], len(sel))
    c = cells["down-2"]
    v = c["methods"]["xmimic"]
    if field == "passed":
        v["passed"] -= 1
    if field in ("net_loss", "drop_given_flat"):
        v["paired"][field] = 0.5
    if field == "quality":
        c["shared"]["pairs"] = 99
    if field == "stance":
        v["support_rate"] = 1.0
    if field == "macro":
        cells["core"]["methods"]["xmimic"]["wall_hits"] = 12
    if field == "interval":
        v["interval"] = [1.0, 0.1]
    if field == "seed":
        v["seed_rates"]["1"] = 0.01
    if field == "survived":
        v["failures"] = {"fall_before_goal": 1}
    if field == "progress":
        cells["core"]["methods"]["xmimic"]["mean_route_progress"] = 0.2
    if field == "interacted":
        cells["core"]["methods"]["xmimic"]["interacted"] -= 1
    if field == "loads":
        v["loaded_foot_frames"] = v["n"] * 9999
    with pytest.raises(ValueError):
        check_cells(cells, [1], len(sel))


def test_zero_paired_flat_passes_stay_undefined():
    from mimicplayground.terrain.release import check_cells

    sel, rows = measurements(8)
    for r in rows["mimicnow", 1]:
        if r["scene"] == "flat":
            r.update(passed=False, reason="no_progress")
    cells = report.summarize(sel, rows, [1])["cells"]
    check_cells(cells, [1], len(sel))
    assert cells["core"]["methods"]["mimicnow"]["paired"]["drop_given_flat"] is None


def test_contact_sensitivity_keeps_probes_out_of_the_core_and_checks_bounds():
    from collections import Counter

    from tools.terrain_contacts import table

    sel, rows = measurements()
    for r in rows["xmimic", 1]:
        if r["scene"] in ("down-2", "boxes-2") and not r["passed"]:
            r["reason"] = "body_contact"
    panel = report.summarize(sel, rows, [1])
    counts = Counter({("xmimic", "down-2"): 1, ("xmimic", "boxes-2"): 1})
    summary = {(r["method"], r["scene"]): r for r in table(panel, counts)}
    core = summary["xmimic", "core"]
    assert core["body_primary"] == core["body_only"] == 1
    assert core["trials"] == 8 * len(sel)
    assert core["pass_without_body_gate"] == core["passed"] + 1
    assert summary["mimicnow", "core"]["body_only"] == 0
    counts["xmimic", "down-2"] = 2
    with pytest.raises(ValueError, match="contacts"):
        table(panel, counts)


@pytest.mark.parametrize("cuts", [(1800,), (1800, 600, 1200)])
def test_public_aggregate_can_be_verified_and_rendered_without_traces(tmp_path, monkeypatch, cuts):
    from dataclasses import asdict

    from mimicplayground.catalog import BONES
    from mimicplayground.compare import read
    from mimicplayground.evaluate import save
    from mimicplayground.terrain import freeze, release
    from mimicplayground.terrain.scenes import digest

    sel, rows = measurements()
    monkeypatch.setattr(release, "COUNT", len(sel))
    total = len(SCENES) * len(sel)
    seeds = [1, 2, 3] if len(cuts) == 3 else [1]
    policies = [
        {
            "method": m,
            "seed": seed,
            "seconds": 1790,
            "policy_sha256": digest([m, seed]),
            "final_policy_sha256": digest([m, seed]),
            "ledger_sha256": digest(["ledger", m, seed]),
            "training": ["v1"],
            "interface": "standard",
            "run_sha256": digest(["run", m, seed]),
            "cutoff_s": 1800,
            "checkpoint_sha256": digest(["ckpt", m]),
            "check_sha256": digest(["check", m]),
            "flat_summary_sha256": digest(["receipt", m, seed]),
            "export_sha256": digest(["export", m]),
            "onnx_max_abs_error": 0,
        }
        for m in report.METHODS
        for seed in seeds
    ]
    spec = {
        "manifest_sha256": "1" * 64,
        "selection_sha256": digest(sel),
        "selection": sel,
        "source": {
            "protocol": BONES.protocol,
            "scope": BONES.scope,
            "revision": "local-v003",
            "init": "p_init",
            "split": "full",
            "states": digest("states"),
            "ids_sha256": digest("ids"),
            "fixture_sha256": digest("f"),
        },
        "coverage": {
            "flat_assigned": BONES.clips,
            "source_clips": BONES.clips,
            "reasons": {"eligible": BONES.clips},
            "selected_groups": len(sel),
            "compatible_groups": len(sel),
            "selected_actors": len(sel) // 2,
            "speed_ranges_m_s": [[0.65, 0.8], [0.85, 1.1], [1.2, 1.5], [1.5, 2.2]],
        },
        "mujoco": "3.7.0",
        "numpy": "2",
        "xml_sha256": "2" * 64,
        "rules": asdict(release.RULES),
        "implementation": freeze._protocol()["implementation"],
        "scenes": {
            k: {"geometry": s.spec, "geometry_sha256": s.digest, "model_sha256": "3" * 64}
            for k, s in SCENES.items()
        },
    }

    def cohort(folder, tag):
        t = int(folder.name)
        entries = [
            dict(
                p,
                seconds=t - 10,
                cutoff_s=t,
                policy_sha256=p["policy_sha256"] if t == 1800 else digest([p["method"], p["seed"], t]),
            )
            for p in policies
        ]
        if t == 1200:
            entries.reverse()
        return {"policies": entries, "cohort_sha256": digest([tag, entries])}

    monkeypatch.setattr(report.queue, "read_cohort", cohort)

    def audit(bundle, spec, folder):
        entries = cohort(folder.parent, spec["manifest_sha256"])["policies"]
        policy = next(v for v in entries if report.queue.label(v) == folder.name)
        measured = deepcopy(rows[policy["method"], 1])
        if policy["cutoff_s"] == 600:
            for row in measured:
                if row["scene"] == "up-1" and row["id"] == 3:
                    row.update(passed=False, reason="no_progress")
        return {
            "inputs": {"policy": policy},
            "trace_sha256": "5" * 64,
            "trials_sha256": "6" * 64,
            "count": total,
            "steps": total * 150,
            "v1_flat_checks": len(sel),
        }, measured

    monkeypatch.setattr(report.replay, "audit", audit)
    result = tmp_path / "release"
    hints = []
    monkeypatch.setattr(report.queue, "release_cache", hints.append)
    roots = [tmp_path / str(t) for t in cuts]
    if len(cuts) == 1:
        report.compare(tmp_path, spec, roots, seeds, result)
        assert hints == []
    else:
        report.compare(tmp_path, spec, roots, seeds, result, release_trace_cache=True)
        assert len(hints) == len(roots) * len(policies)
        assert set(hints) == {r / report.queue.label(p) for r in roots for p in policies}
    assert release.verify(result)["trials"] == len(policies) * total * len(cuts)
    release.dashboard(result, tmp_path / "offline.html")
    assert (result / "index.html").read_bytes() == (tmp_path / "offline.html").read_bytes()
    from tools.terrain_contacts import measure

    monkeypatch.setattr(freeze, "load", lambda path: spec)
    if len(cuts) == 3:
        with pytest.raises(ValueError, match="30-minute aggregate"):
            measure(tmp_path, tmp_path / "1200", result)
    else:
        with pytest.raises(ValueError, match="three-seed"):
            measure(tmp_path, tmp_path / "1800", result)
    data = read(result / "summary.json")
    assert "selection" not in data and "motions.npy" not in str(data)
    panel = data["panels"]["1800"]
    # The dashboard embeds the whole JSON. Never echo unreviewed per-motion fields.
    cell = panel["cells"]["core"]
    row = cell["methods"]["xmimic"]
    for section in (
        data,
        data["source"],
        data["replay"],
        data["coverage"],
        data["scenes"]["up-2"],
        panel,
        panel["policies"][0],
        panel["core_contrasts"][0],
        cell,
        cell["shared"],
        row,
        row["paired"],
    ):
        section["private_note"] = "runs/private/source_name"
        with pytest.raises(ValueError):
            release.check(data)
        del section["private_note"]
    if data["changes"]:
        data["changes"]["600-1800"]["core"]["xmimic"]["motion_ids"] = [123]
        with pytest.raises(ValueError):
            release.check(data)
        del data["changes"]["600-1800"]["core"]["xmimic"]["motion_ids"]
    save(result / "summary.json", dict(data, selection=sel))
    with pytest.raises(ValueError):
        release.dashboard(result, tmp_path / "leaked.html")
    assert not (tmp_path / "leaked.html").exists()
    assert panel["policies"][0]["flat_summary_sha256"] == policies[0]["flat_summary_sha256"]
    assert panel["policies"][0]["final_policy_sha256"] == policies[0]["final_policy_sha256"]
    assert "runner_sha256" in data["replay"]
    if len(cuts) == 3:
        change = data["changes"]["600-1800"]["core"]["xmimic"]
        assert change["gained"] == 3 and change["lost"] == 0
        change.update(gained=4, lost=1)
        with pytest.raises(ValueError, match="time pair"):
            release.check(data)
        change.update(gained=3, lost=0)
        old = data["panels"]["600"]["policies"][0]
        receipt = old["flat_summary_sha256"]
        old["flat_summary_sha256"] = digest("other sweep")
        with pytest.raises(ValueError, match="provenance"):
            release.check(data)
        old["flat_summary_sha256"] = receipt
        for field, bad in [("training_sha256", digest("different training")), ("interface", "residual")]:
            mixed = deepcopy(data)
            for one in mixed["panels"].values():
                for p in one["policies"]:
                    if p["seed"] == 2 and p["method"] == "xmimic":
                        p[field] = bad
            with pytest.raises(ValueError, match="provenance"):
                release.check(mixed)
    for obj, field, bad in [
        (data, "numpy", "/private/location"),
        (data["source"], "revision", "runs/private"),
        (data["coverage"], "speed_ranges_m_s", [[0.6, 1.4]] * 4),
        (data["coverage"], "reasons", {"eligible": BONES.clips - 1, "private_take": 1}),
        (data, "implementation", {"freeze": digest("freeze"), "private_path": digest("path")}),
        (data, "xml_sha256", "invalid"),
        (data["replay"], "runner_sha256", "invalid"),
        (data["source"], "states", "invalid"),
        (panel, "min_shared_motions", 0),
        (panel["bootstrap"], "draws", 1),
        (panel, "cohort_sha256", "invalid"),
        (panel["policies"][0], "final_policy_sha256", digest("other")),
        (panel["policies"][0], "steps", total * 201),
        (panel["policies"][0], "onnx_max_abs_error", -1),
    ]:
        before = obj[field]
        obj[field] = bad
        with pytest.raises(ValueError):
            release.check(data)
        obj[field] = before
    del panel["policies"][0]["check_sha256"]
    with pytest.raises(ValueError, match="provenance"):
        release.check(data)
    data["diagnostic_only"] = False
    save(result / "summary.json", data)
    with pytest.raises(ValueError, match="protocol"):
        release.verify(result)
