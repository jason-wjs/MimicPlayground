"""Additional scaling views share only the relevant controller sets and denominators."""

import json
from pathlib import Path

import pytest

from mimicplayground import dashboard, scaling_view
from mimicplayground.compare import read
from mimicplayground.evaluate import save

ROOT = Path(__file__).resolve().parents[1] / "benchmarks/scaling_g1_v1"


def test_nabla_recipes_compare_the_same_six_controllers_within_both_bones_panels(tmp_path):
    inputs = dashboard.release_inputs(ROOT.parent)
    assert inputs["nabla_recipes"] == ROOT / "nabla_recipes.json"
    report = read(inputs["nabla_recipes"])
    report["rows"][0]["motion_path"] = "private"
    path = tmp_path / "diagnostic.json"
    save(path, report)
    panels = dashboard.cohort_series(inputs["cohorts"], nabla_recipes=path)
    assert "private" not in json.dumps(panels)
    assert len(panels) == 6
    views = []
    for panel in panels:
        if panel["policies"] == 9:
            assert all("nabla_recipes" not in p for p in panel["profiles"])
            continue
        assert panel["scope"] == "bones129k"
        views.append([p["nabla_recipes"] for p in panel["profiles"]])
    assert len(views) == 2 and views[0] == views[1]
    assert [v["shared"] for v in views[0]] == [259, 243, 245]
    nominal = views[0][0]
    assert nominal["delta"] == pytest.approx(-2.643, abs=0.001)
    assert [r["seed"] for r in nominal["rows"]] == [1, 2, 3]
    assert sum(r["lost"] for r in nominal["rows"]) == sum(r["recovered"] for r in nominal["rows"]) == 22
    assert nominal["rows"][0]["updates"] == [3000, 2880]
    with pytest.raises(ValueError):
        dashboard.cohort_series([ROOT / "cohorts/bones129k-official-four.json"], nabla_recipes=path)


@pytest.mark.parametrize(
    "alter",
    [
        lambda d: d.update(same_launcher=True),
        lambda d: d.update(same_training_script=True),
        lambda d: d.update(same_motion_cache=1),
        lambda d: d.update(same_residual_adapter=False),
        lambda d: d.update(timing_eligible=True),
        lambda d: d.update(xml_sha256="0" * 64),
        lambda d: d["matched"][0].update(training_set="full323k"),
        lambda d: d["matched"][0].update(sd_official_mpjpe_mm=2),
        lambda d: d["rows"][0].update(official_checkpoint_s=1770),
        lambda d: d["rows"][0].update(budget30_updates=2048),
        lambda d: d["rows"][0].update(pair_lost=12, pair_recovered=11),
        lambda d: d["rows"].pop(),
    ],
)
def test_nabla_recipes_reject_revision_or_controller_mismatch(tmp_path, alter):
    report = read(ROOT / "nabla_recipes.json")
    alter(report)
    path = tmp_path / "diagnostic.json"
    save(path, report)
    with pytest.raises(ValueError):
        dashboard.cohort_series(sorted((ROOT / "cohorts").glob("*.json")), nabla_recipes=path)


def test_source_differences_and_recipe_differences_have_separate_intersections():
    inputs = dashboard.release_inputs(ROOT.parent)
    assert inputs["scaling_sources"] == ROOT / "sources.json"
    assert inputs["scaling_recipes"] == ROOT / "recipes.json"
    rows = dashboard.scaling_series(
        inputs["scaling"], sources=inputs["scaling_sources"], recipes=inputs["scaling_recipes"]
    )
    assert len(rows) == 18
    for p in rows:
        assert list(p["sources"]) == ["all", "motion_decode", "100style"]
        assert p["sources"]["all"]["shared_clips"] == p["clips"]
        assert [q["seed"] for q in p["recipes"]["rows"]] == [1, 2, 3]
        assert all(q["seconds"][1] <= 1800 for q in p["recipes"]["rows"])
    mn = next(
        p
        for p in rows
        if p["method"] == "mimicnow" and p["recipe"] == "official" and p["profile"] == "nominal"
    )
    assert mn["full323k"]["mean_root_xy_cm"] < mn["bones129k"]["mean_root_xy_cm"]
    assert mn["sources"]["all"]["root_xy_cm"]["mean_delta"] > 0
    assert mn["sources"]["motion_decode"]["root_xy_cm"]["mean_delta"] < 0
    assert mn["recipes"]["shared"] == 296 and mn["clips"] == 295


def test_only_public_fields_enter_the_page(tmp_path):
    paths = {}
    for key in ("sources", "recipes"):
        raw = read(ROOT / f"{key}.json")
        for r in raw["rows"]:
            r["gpu"] = "private-device"
            if key == "sources":
                r["mpjpe_mm"]["trace"] = "private-id"
        raw["rows"].reverse()
        paths[key] = tmp_path / f"{key}.json"
        save(paths[key], raw)
    series = dashboard.scaling_series(ROOT / "summary.json", **paths)
    assert "private-" not in json.dumps(series)
    assert all(
        "sources" not in p and "recipes" not in p for p in dashboard.scaling_series(ROOT / "summary.json")
    )


@pytest.mark.parametrize(
    "name,change",
    [
        ("sources", lambda d: d.update(seeds=[True, 2, 3])),
        ("sources", lambda d: d["rows"][0].update(subset="invalid")),
        ("sources", lambda d: d["rows"][0].update(total_sources=148)),
        ("sources", lambda d: d["rows"][0].update(shared_sources=150)),
        ("sources", lambda d: d["rows"][1]["mpjpe_mm"].update(improved=1)),
        ("sources", lambda d: d["rows"][1]["mpjpe_mm"].update(improved_all_seeds=101)),
        ("sources", lambda d: d["rows"][0]["root_xy_cm"].update(seed_deltas=[0, 0, 0])),
        ("sources", lambda d: d["rows"][0]["mpjpe_mm"].update(leave_one_out=[-9, -8])),
        ("sources", lambda d: d["rows"][2].update(bones_failed=0, full_failed=5)),
        ("sources", lambda d: d["rows"].pop()),
        ("recipes", lambda d: d["matched"][0].update(mean_official_mpjpe_mm=1)),
        ("recipes", lambda d: d["matched"][0].update(sd_budget30_minus_official_mpjpe_mm=10)),
        ("recipes", lambda d: d["rows"][0].update(seed=True)),
        ("recipes", lambda d: d["rows"][0].update(pair_lost=4)),
        ("recipes", lambda d: d["rows"][0].update(official_failed=5)),
        ("recipes", lambda d: d["rows"][0].update(budget30_checkpoint_s=44)),
        ("recipes", lambda d: d["rows"][0].update(budget30_updates=1)),
        ("recipes", lambda d: d["rows"][0].update(shared_clips=296)),
        ("recipes", lambda d: d["rows"][0].update(budget30_minus_official_mpjpe_mm=1.3)),
        ("recipes", lambda d: d["rows"].append(d["rows"][0])),
        ("recipes", lambda d: d.update(xml_sha256="4" * 64)),
    ],
)
def test_independent_reports_must_correspond_to_scaling_inputs(tmp_path, name, change):
    data = read(ROOT / f"{name}.json")
    change(data)
    p = tmp_path / "wrong.json"
    save(p, data)
    with pytest.raises(ValueError):
        dashboard.scaling_series(ROOT / "summary.json", **{name: p})


def test_unavailable_sources_produce_no_score():
    assert scaling_view.source_effect(None, 0) is None
    with pytest.raises(ValueError):
        scaling_view.source_effect(None, 1)
    with pytest.raises(ValueError):
        scaling_view.source_effect({"mean_delta": 0}, 0)


@pytest.mark.parametrize("key", ["scaling_recipes", "scaling_sources"])
def test_standalone_supplement_fails_without_summary(tmp_path, key):
    with pytest.raises(ValueError, match="--scaling"):
        dashboard.build([], tmp_path / "out", **{key: ROOT / "unused.json"})


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(xml_sha256="0" * 64),
        lambda d: d["matched"][0].update(seeds=[True, 2, 3]),
        lambda d: d["matched"][0].update(mean_mpjpe_mm=10),
        lambda d: d["matched"][0].update(source_groups=150),
        lambda d: d["matched"][0].update(qpos_groups=100),
        lambda d: d["matched"][0].update(sd_mpjpe_mm=-0.5),
        lambda d: d["matched"][0].update(mean_joint_mae_deg=None),
        lambda d: d["matched"][0].update(mean_root_xy_cm=0),
        lambda d: d["matched"][0].update(motion_decode_clips=234),
        lambda d: d["rows"][3].update(seed=True),
        lambda d: d["rows"][3].update(heldout_success=0),
        lambda d: d["rows"][3].update(heldout_failed=False),
        lambda d: d["rows"][3].update(updates=1.5),
        lambda d: d["rows"][3].update(checkpoint_s=True),
        lambda d: d["rows"][3].update(paired_clips=0),
        lambda d: d["pairs"][1].update(common_success=293),
        lambda d: d["pairs"][1].update(full_minus_bones_mpjpe_mm=0),
    ],
)
def test_baseline_must_be_consistent_before_attaching_supplements(tmp_path, change):
    data = read(ROOT / "summary.json")
    change(data)
    path = tmp_path / "summary.json"
    save(path, data)
    with pytest.raises(ValueError):
        dashboard.scaling_series(path)


def test_empty_intersection_has_no_error_measurements():
    assert scaling_view.measures({"clips": 0})["mean_mpjpe_mm"] is None
    with pytest.raises(ValueError):
        scaling_view.measures({"clips": 0, "mean_mpjpe_mm": 0})


def test_calibration_is_optional_and_never_contributes_to_the_panel(tmp_path):
    original = ROOT / "summary.json"
    data = read(original)
    for name in ("rows", "pairs"):
        data[name] = [p for p in data[name] if p["seed"] != 0]
    path = tmp_path / "formal.json"
    save(path, data)
    assert dashboard.scaling_series(original) == dashboard.scaling_series(path)
