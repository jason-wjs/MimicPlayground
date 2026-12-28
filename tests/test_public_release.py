import json
from pathlib import Path

import pytest

from mimicplayground import dashboard

COHORTS = Path(__file__).resolve().parents[1] / "benchmarks/scaling_g1_v1/cohorts"


def test_public_aggregates_can_rebuild_the_offline_leaderboard(tmp_path):
    root = Path(__file__).resolve().parents[1] / "benchmarks"
    dest = tmp_path / "index.html"
    release = root / "official_g1_v1"
    result = dashboard.build(
        [release / "comparison.json", release / "calibration.json"],
        dest,
        scaling=root / "scaling_g1_v1/summary.json",
        cohorts=sorted(COHORTS.glob("*.json")),
        studies=sorted((root / "g1_studies_v1").glob("*.json")),
        paired=[root / "paired304k_v1/data.json", root / "paired304k_v1/standing_pd.json"],
        diagnostics=[root / "g1_dev_v1/bones129k.json", root / "g1_dev_v1/full323k.json"],
    )
    assert result["runs"] >= 6 and result["groups"] == 2
    html = dest.read_text()
    payload = json.loads(html.split(dashboard.PLACEHOLDER)[1].split("</script>")[0])
    assert [g["cohort"] for g in payload["groups"]] == ["comparison", "calibration"]
    for group in payload["groups"]:
        assert group["clips"] == 129514
        assert all(row["count"] == group["clips"] for row in group["fixed"])
        assert group["baseline"] == "partymimic"
    assert len(payload["dev"]) == 2
    assert any(s["kind"] == "duration" and s["cut"] == 600 for s in payload["studies"])
    assert payload["paired"]["trials"][0]["recipe"] == "standing-pd"
    assert all(t["native"]["common"] is None for t in payload["paired"]["trials"][0]["rows"])
    held = next(
        c
        for c in payload["cohorts"]
        if c["scope"] == "bones129k" and c["recipe"] == "official" and c["policies"] == 9
    )
    assert [p["shared"] for p in held["profiles"]] == [291, 293, 293]
    assert all(len(p["rows"]) == 3 for p in held["profiles"])
    assert all(len(row["seeds"]) == 3 for row in held["profiles"][0]["rows"])
    assert not any(x in html for x in ("/home/", "/tmp/", "/data_", ".onnx", "source_motion"))
    assert "matchedSeeds" in html and "comparison" in html


@pytest.mark.parametrize("case", ["missing", "duplicated", "mean", "clips", "selection", "private"])
def test_cross_method_view_requires_the_same_nine_policies_and_motion_selection(tmp_path, case):
    d = json.loads((COHORTS / "bones129k-official.json").read_text())
    if case == "missing":
        d["rows"].pop()
    elif case == "duplicated":
        d["rows"][-1] = d["rows"][0]
    elif case == "mean":
        d["matched"][0]["mean_shared_mpjpe_mm"] += 1
    elif case == "clips":
        d["rows"][0]["shared_clips"] -= 1
    elif case == "selection":
        d["selection_sha256"] = "b" * 64
    else:
        d["rows"][0]["names"] = ["private"]
        d["matched"][0]["source_path"] = "private"
    path = tmp_path / "sample.json"
    path.write_text(json.dumps(d))
    if case == "private":
        assert "private" not in json.dumps(dashboard.cohort_series([path]))
        with pytest.raises(ValueError):
            dashboard.cohort_series([path, path])
    else:
        with pytest.raises(ValueError):
            dashboard.cohort_series([path])


def test_wider_method_intersection_stays_separate_and_requires_all_seeds(tmp_path):
    original = COHORTS / "bones129k-official.json"
    d = json.loads(original.read_text())
    d["methods"].append("nablamimic")
    for key in ("rows", "matched"):
        extra = [r | {"method": "nablamimic"} for r in d[key] if r["method"] == "mimicnow"]
        d[key].extend(extra)
    path = tmp_path / "wider.json"
    path.write_text(json.dumps(d))
    panels = dashboard.cohort_series([path, original])
    assert [p["policies"] for p in panels] == [9, 12]
    assert len(panels[1]["profiles"][0]["rows"]) == 4
    d["rows"].pop()
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        dashboard.cohort_series([original, path])
