import copy
import json
import runpy
from pathlib import Path

import pytest

from mimicplayground import dashboard, long_view


@pytest.fixture(scope="module")
def examples():
    sample = runpy.run_path(str(Path(__file__).with_name("test_full_long_curve.py")))
    return sample["BASE"]["example"], sample["example"]


@pytest.fixture(scope="module")
def release(examples):
    return [make((1, 2, 3), (1,)) for make in examples]


def test_fixed_support_for_every_curve_and_the_terminal_pair(release):
    last, history = copy.deepcopy(release)
    history["rows"].reverse()
    last["pairs"].reverse()
    result = long_view.checked(last, history)
    assert "sha256" not in json.dumps(result)
    dr = result["mimicnow"]["profiles"]["dr"]
    assert dr["pairs"][0]["common"] == 295 and dr["matched"]["clips"] == 293
    trial = dr["pairs"][0]["history"]
    assert trial["clips"] == 292
    assert [p["cut"] for p in trial["points"]] == [900, 1800, 2700, 3600]
    assert trial["points"][0]["bones129k"]["seconds"] == 883
    assert trial["points"][0]["bones129k"]["updates"] is None
    assert trial["points"][-1]["full323k"]["failed"] == dr["pairs"][0]["full323k"]["failed"]
    assert dr["history"]["clips"] == 284
    assert len(dr["history"]["points"]) == 4
    assert "history" not in result["partymimic"]["profiles"]["dr"]
    assert "history" in result["partymimic"]["profiles"]["dr"]["pairs"][0]


def test_earlier_histories_can_follow_the_endpoints_in_a_later_release(examples, tmp_path):
    terminal, earlier = examples
    end, curve = terminal((1, 2), (1,)), earlier((1,), ())
    root = tmp_path / "scaling_g1_v1"
    root.mkdir()
    ref = Path(__file__).resolve().parents[1] / "benchmarks/official_g1_v1/comparison.json"
    (tmp_path / "official_g1_v1").mkdir()
    (tmp_path / "official_g1_v1/comparison.json").symlink_to(ref)
    curve["rows"][0]["private"] = "/private/DO-NOT-PUBLISH"
    path = root / "long_curve.json"
    path.write_text(json.dumps(curve))
    out = tmp_path / "report.html"
    inputs = dashboard.release_inputs(tmp_path)
    assert inputs["long_curve"] == path
    with pytest.raises(ValueError, match="long-study"):
        dashboard.build(**inputs, out=out)
    (root / "long3600.json").write_text(json.dumps(end))
    dashboard.build(**dashboard.release_inputs(tmp_path), out=out)
    assert "DO-NOT-PUBLISH" not in out.read_text()
    data = json.loads(out.read_text().split(dashboard.PLACEHOLDER)[1].split("</script>")[0])
    first, second = data["long_study"]["mimicnow"]["profiles"]["nominal"]["pairs"]
    assert first["history"]["clips"] == 296 and "history" not in second


@pytest.mark.parametrize(
    "issue",
    [
        "cuts",
        "duplicate",
        "seed",
        "policy",
        "weight",
        "late",
        "early",
        "updates",
        "support",
        "count",
        "bounds",
        "runtime",
        "common",
        "cache",
        "condition",
        "mean",
        "sd",
        "hash",
        "repeat_checkpoint",
        "repeat_policy",
        "terminal_clips",
        "terminal_sd",
    ],
)
def test_history_checks_inputs_support_and_exact_endpoints(release, issue):
    last, d = copy.deepcopy(release)
    if issue == "cuts":
        d["cuts"][0] = 880
    elif issue == "duplicate":
        d["rows"].append(d["rows"][0])
    elif issue == "seed":
        d["rows"][0]["seed"] = True
    elif issue == "policy":
        d["rows"][0]["policy_sha256"] = "7" * 64
    elif issue == "weight":
        for row in d["rows"]:
            if row["cut_s"] == 3600:
                row["checkpoint_sha256"] = "7" * 64
    elif issue == "late":
        d["rows"][0]["checkpoint_s"] = 900.1
    elif issue == "early":
        next(r for r in d["rows"] if r["cut_s"] == 2700)["checkpoint_s"] = 1800
    elif issue == "updates":
        next(r for r in d["rows"] if r["method"] == "partymimic")["updates"] = None
    elif issue == "support":
        d["rows"][0]["shared_clips"] -= 1
    elif issue == "count":
        d["rows"][0]["heldout_failed"] += 1
    elif issue == "bounds":
        for r in d["rows"]:
            if r["profile"] == "dr":
                r["shared_clips"] = 100
    elif issue == "runtime":
        d["ort"] = "2.0.0"
    elif issue == "common":
        d["pairs"][0]["common_success"] -= 1
    elif issue == "cache":
        d["pairs"][1]["same_cache_start"] = False
    elif issue == "condition":
        d["matched"].pop()
    elif issue == "mean":
        next(r for r in d["matched"] if r["profile"] == "nominal")["mean_mpjpe_mm"] += 1
    elif issue == "sd":
        d["matched"][0]["sd_root_xy_cm"] = float("nan")
    elif issue.startswith("repeat_"):
        field = issue.removeprefix("repeat_") + "_sha256"
        for row in d["rows"]:
            if row["cut_s"] in (900, 1800):
                row[field] = "8" * 64
    elif issue == "terminal_clips":
        for row in d["matched"]:
            if row["profile"] == "dr":
                row["clips"] -= 1
    elif issue == "terminal_sd":
        next(r for r in last["matched"] if r["profile"] == "nominal")["sd_root_xy_cm"] += 1
    else:
        last["rows"][0]["checkpoint_sha256"] = "3" * 64
    with pytest.raises(ValueError):
        long_view.checked(last, d)
