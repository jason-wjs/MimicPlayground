"""The fast working-set comparison must stay independent of ordinary rankings."""

import json
import runpy
from pathlib import Path

import pytest

from mimicplayground import dashboard, fast_view
from mimicplayground.catalog import BONES, FULL


def test_release_discovers_only_explicit_fast_study_and_keeps_it_out_of_rankings(tmp_path):
    release = tmp_path / "official_g1_v1"
    release.mkdir()
    fixtures = Path(__file__).resolve().parents[1] / "benchmarks/official_g1_v1"
    (release / "calibration.json").symlink_to(fixtures / "calibration.json")
    path = tmp_path / "scaling_g1_v1/nabla_fast.json"
    path.parent.mkdir()
    assert dashboard.release_inputs(tmp_path)["fast_study"] is None
    raw = report(1)
    path.write_text(json.dumps(raw))
    doc = tmp_path / "study.html"
    inputs = dashboard.release_inputs(tmp_path)
    assert inputs["fast_study"] == path
    dashboard.build(**inputs, out=doc)
    data = json.loads(doc.read_text().split(dashboard.PLACEHOLDER)[1].split("</script>")[0])
    assert data["fast_study"] == fast_view.checked(raw)
    assert data["scaling"] == []
    assert "fast-rotation" not in json.dumps(data["groups"])
    with pytest.raises(ValueError):
        dashboard.scaling_series(path)


def report(n=3):
    fixtures = runpy.run_path(str(Path(__file__).with_name("test_full_nabla_fast.py")))
    # Round-trip the released document so mutations cannot change the producer's module constants.
    data = fixtures["fast"].report(*fixtures["example"](tuple(range(1, n + 1))))
    return json.loads(json.dumps(data))


@pytest.mark.parametrize("n", [1, 2, 3])
def test_pairwise_deltas_remain_available_for_partial_studies(n):
    raw = report(n)
    raw["rows"][0]["trace"] = "private"
    raw["pairs"][0]["run"] = "private"
    result = fast_view.checked(raw)
    assert "private" not in json.dumps(result)
    assert result["seeds"] == list(range(1, n + 1))
    assert len(result["profiles"]) == 3
    dr = result["profiles"]["dr"]
    assert len(dr["pairs"]) == n
    first = dr["pairs"][0]
    assert first["common"] == 295 and first["recovered"] == 1 and first["lost"] == 0
    assert first[BONES.scope]["failed"] == 1 and first[FULL.scope]["failed"] == 0
    assert first["delta"] == pytest.approx(-5)
    if n == 3:
        assert dr["matched"]["clips"] == 293
        assert dr["matched"][FULL.scope]["mpjpe"] == pytest.approx(dr["matched"][BONES.scope]["mpjpe"] - 5)
    else:
        assert dr["matched"] is None


def test_last_save_counts_only_the_sets_already_seen_by_the_actor():
    raw = report(1)
    for row in raw["rows"]:
        if row["training_set"] == FULL.scope:
            row.update(
                updates=2560,
                last_actor_shards_available=160,
                last_actor_clips_available=319439,
                first_all_shards_save_s=None,
            )
    value = fast_view.checked(raw)["profiles"]["nominal"]["pairs"][0][FULL.scope]
    assert value["clips"] == 319439 and value["all_s"] is None
    for row in raw["rows"]:
        if row["training_set"] == FULL.scope:
            row["first_all_shards_save_s"] = 1.0
    with pytest.raises(ValueError):
        fast_view.checked(raw)


def test_no_common_motions_produces_no_pose_estimate():
    raw = report()
    for item in raw["rows"]:
        item.update(heldout_failed=296, heldout_success=0, paired_clips=0, paired_mpjpe_mm=None)
    for pair in raw["pairs"]:
        pair.update(common_success=0, common_failed=296, lost=0, recovered=0, full_minus_bones_mpjpe_mm=None)
    for mean in raw["matched"]:
        mean.update(clips=0, mean_mpjpe_mm=None, sd_mpjpe_mm=None)
    panel = fast_view.checked(raw)["profiles"]["dr"]
    assert panel["pairs"][1]["delta"] is None
    assert panel["matched"][FULL.scope]["mpjpe"] is None


def test_six_policy_intersection_reconstructs_a_mean_when_all_pairs_are_identical():
    raw = report()
    entry = next(m for m in raw["matched"] if m["profile"] == "nominal")
    entry["mean_mpjpe_mm"] += 1
    with pytest.raises(ValueError, match="matched comparison"):
        fast_view.checked(raw)


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(timing_eligible=True),
        lambda d: d.update(seeds=[True, 2, 3]),
        lambda d: d.update(complete=False),
        lambda d: d.update(study_revision="0" * 40),
        lambda d: d["working_set"].update(ws_swap=320),
        lambda d: d["training_sets"][FULL.scope].update(states="0" * 64),
        lambda d: d["rows"][0].update(updates=2881),
        lambda d: d["rows"][0].update(updates=2816),
        lambda d: d["rows"][0].update(first_all_shards_save_s=1799.0),
        lambda d: d["rows"][0].update(last_actor_clips_available=123),
        lambda d: d["rows"][0].update(recipe="budget30"),
        lambda d: d["rows"][0].update(paired_mpjpe_mm=float("nan")),
        lambda d: d["rows"][0].update(max_logged_replay_rows=162),
        lambda d: d["rows"][0].update(heldout_success=0.25),
        lambda d: d["rows"].pop(),
        lambda d: d["pairs"].append(d["pairs"][0]),
        lambda d: d["pairs"][0].update(lost=3),
        lambda d: d["pairs"][0].update(full_minus_bones_mpjpe_mm=77),
        lambda d: d["matched"].clear(),
        lambda d: d["matched"][0].update(clips=250),
        lambda d: d["matched"][0].update(mean_mpjpe_mm=-1),
    ],
)
def test_invalid_or_mixed_fast_studies_are_rejected(change):
    raw = report()
    change(raw)
    with pytest.raises(ValueError):
        fast_view.checked(raw)
