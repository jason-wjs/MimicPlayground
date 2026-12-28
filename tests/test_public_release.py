import json
from pathlib import Path

from mimicplayground import dashboard


def test_public_aggregates_can_rebuild_the_offline_leaderboard(tmp_path):
    root = Path(__file__).resolve().parents[1] / "benchmarks"
    dest = tmp_path / "index.html"
    release = root / "official_g1_v1"
    result = dashboard.build(
        [release / "comparison.json", release / "calibration.json"],
        dest,
        scaling=root / "scaling_g1_v1/summary.json",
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
    assert not any(x in html for x in ("/home/", "/tmp/", "/data_", ".onnx", "source_motion"))
    assert "matchedSeeds" in html and "comparison" in html
