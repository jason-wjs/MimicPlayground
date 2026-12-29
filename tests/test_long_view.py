"""One-hour library comparisons are independent of the 30-minute leaderboards."""

import copy
import json
import runpy
from pathlib import Path

import pytest

from mimicplayground import dashboard, long_view
from mimicplayground.catalog import BONES, FULL


@pytest.fixture(scope="module")
def example():
    return runpy.run_path(str(Path(__file__).with_name("test_full_long3600.py")))["example"]


@pytest.fixture(scope="module")
def report(example):
    return example()


def test_only_the_named_diagnostic_is_read_and_no_private_data_reaches_the_html(tmp_path, example):
    root = tmp_path / "official_g1_v1"
    root.mkdir()
    source = Path(__file__).resolve().parents[1] / "benchmarks/official_g1_v1/calibration.json"
    (root / "calibration.json").symlink_to(source)
    path = tmp_path / "scaling_g1_v1/long3600.json"
    path.parent.mkdir()
    (path.parent / "other.json").write_text("{}")
    assert dashboard.release_inputs(tmp_path)["long_study"] is None
    raw = example((1,), ())
    raw["pairs"][0]["gpu"] = raw["rows"][0]["cache"] = "my-private-id"
    path.write_text(json.dumps(raw))
    inputs = dashboard.release_inputs(tmp_path)
    assert inputs["long_study"] == path
    doc = tmp_path / "study.html"
    dashboard.build(**inputs, out=doc)
    payload = json.loads(doc.read_text().split(dashboard.PLACEHOLDER)[1].split("</script>")[0])
    assert "my-private-id" not in doc.read_text()
    assert payload["long_study"] == long_view.checked(raw)
    assert payload["scaling"] == [] and "long3600" not in json.dumps(payload["groups"])
    with pytest.raises(ValueError):
        dashboard.scaling_series(path)


@pytest.mark.parametrize(
    "mn,party", [((), (1,)), ((1, 2), (1,)), ((1, 2, 3), (1, 2)), ((1, 2, 3), (1, 2, 3))]
)
def test_every_method_has_its_own_intersection(example, mn, party):
    raw = example(mn, party)
    raw["pairs"].reverse()
    raw["rows"].reverse()
    result = long_view.checked(raw)
    for method, seeds in (("mimicnow", mn), ("partymimic", party)):
        if not seeds:
            assert method not in result
            continue
        data = result[method]
        assert data["seeds"] == list(seeds)
        assert list(data["profiles"]) == ["nominal", "delay20", "dr"]
        dr = data["profiles"]["dr"]
        assert len(dr["pairs"]) == len(seeds)
        pair = dr["pairs"][0]
        assert pair["seed"] == 1 and pair["common"] == 295
        assert pair["recovered"] == 1 and pair["lost"] == 0
        assert pair["delta"] == pytest.approx(-5)
        assert pair[FULL.scope]["seconds"] == 3581
        assert pair[BONES.scope]["updates"] == (12101 if method == "mimicnow" else 27601)
        if len(seeds) == 3:
            assert dr["matched"]["clips"] == 293
            assert dr["matched"][BONES.scope]["mpjpe"] == pytest.approx(
                dr["matched"][FULL.scope]["mpjpe"] + 5
            )
        else:
            assert dr["matched"] is None


def test_no_shared_successes_do_not_yield_a_paired_score(example):
    raw = example((), (1,))
    for row in raw["rows"]:
        row.update(heldout_failed=296, heldout_success=0, paired_clips=0, paired_mpjpe_mm=None)
    for pair in raw["pairs"]:
        pair.update(common_success=0, common_failed=296, lost=0, recovered=0, full_minus_bones_mpjpe_mm=None)
    point = long_view.checked(raw)["partymimic"]["profiles"]["dr"]["pairs"][0]
    assert point["delta"] is None and point["common"] == 0


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(schema="scaling-g1-v1"),
        lambda d: d.update(timing_eligible=True),
        lambda d: d.update(diagnostic_only=False),
        lambda d: d.update(complete=False),
        lambda d: d.update(budget_s=1800),
        lambda d: d.update(ids_sha256="0" * 64),
        lambda d: d["training_sets"][BONES.scope].update(states="0" * 64),
        lambda d: d["seeds_by_method"].update(partymimic=[True, 2, 3]),
        lambda d: d["seeds_by_method"].update(mimicnow=[1, 3]),
        lambda d: d["seeds_by_method"].update(other=[]),
        lambda d: d["rows"].pop(),
        lambda d: d["rows"][0].update(method="nablamimic"),
        lambda d: d["rows"][0].update(recipe="budget30"),
        lambda d: d["rows"][0].update(training_reference="compact-qd"),
        lambda d: d["rows"][0].update(checkpoint_s=3600.0001),
        lambda d: d["rows"][0].update(checkpoint_s=3599),
        lambda d: d["rows"][0].update(updates=True),
        lambda d: d["rows"][0].update(heldout_success=False),
        lambda d: d["rows"][0].update(paired_mpjpe_mm=float("nan")),
        lambda d: d["pairs"].append(d["pairs"][0]),
        lambda d: d["pairs"][0].update(same_gpu=False),
        lambda d: d["pairs"][0].update(same_cache_start=1),
        lambda d: d["pairs"][0].update(common_success=2),
        lambda d: d["pairs"][0].update(full_minus_bones_mpjpe_mm=11),
        lambda d: d["matched"].pop(),
        lambda d: d["matched"][0].update(clips=250),
        lambda d: d["matched"][0].update(mean_mpjpe_mm=400),
    ],
)
def test_inconsistent_data_or_controls_are_rejected(report, change):
    raw = copy.deepcopy(report)
    change(raw)
    with pytest.raises(ValueError):
        long_view.checked(raw)
