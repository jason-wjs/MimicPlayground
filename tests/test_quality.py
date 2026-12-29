"""Only a complete three-profile save can meet the simultaneous quality bounds."""

import json
from copy import deepcopy

import pytest

from mimicplayground import boards, dashboard, quality, report
from mimicplayground.catalog import BONES

GATES = {"mpjpe_mm": 15.2, "dr_failed": 7}


def save(seconds, **kw):
    return {
        "run": "alpha-official-s1",
        "method": "alpha",
        "seed": 1,
        "recipe": "official",
        "failed": 0,
        "full": True,
        "complete": True,
        "count": BONES.clips,
        "seconds": seconds,
        "file": "secret.npz",
        "mpjpe_mm": 15.2,
        "delay20_failed": 2,
        "dr_failed": 7,
        "p99_ms": 2.5,
        "joint_deg": 2.0,
        "dr_mpjpe_mm": 17.0,
        "saturation": 0.01,
        "rate": 1.9,
    } | kw


def table(*rows):
    return boards.boards([rows], GATES) | {"scope": BONES.scope}


def test_same_save_must_pass_all_limits_and_only_complete_evidence_can_pass():
    too_many_failures = save(5, dr_failed=8)
    too_far = save(10, mpjpe_mm=15.2000000001)
    a = table(too_many_failures, too_far)
    speed = a["speedrun"][0]
    assert speed["time_to_coverage_s"] == 5
    assert speed["time_to_quality_s"] is None
    assert speed["quality"]["status"] == "not_reached"
    later = save(30)
    b = table(too_many_failures, too_far, later)
    speed = b["speedrun"][0]
    assert speed["time_to_quality_s"] == speed["quality"]["observed_s"] == 30
    assert speed["quality"]["status"] == "certified"
    assert speed["quality"]["next_save_s"] is None
    assert speed["quality"]["checks"][0]["metrics"] == {"mpjpe_mm": 15.2, "dr_failed": 8}
    assert "secret" not in json.dumps(speed["quality"])
    assert dashboard.group(b)["speed"][0]["quality"] == speed["quality"]
    csv = report.speed_row(speed)
    assert "quality" not in csv and csv["quality_status"] == "certified"
    assert csv["quality_observed_s"] == 30


@pytest.mark.parametrize("full", [True, False])
def test_zero_failure_earlier_save_with_missing_metrics_blocks_quality_time(full):
    first = save(2, full=False, complete=False, failed=1)
    pending = save(10, full=full, complete=False)
    a = table(first, pending, save(20), save(25, failed=1))
    speed = a["speedrun"][0]
    assert speed["time_to_quality_s"] is None
    assert speed["quality"]["status"] == "unresolved"
    assert speed["quality"]["observed_s"] == 20
    assert speed["quality"]["next_save_s"] == 10
    assert [r["metrics"] for r in speed["quality"]["checks"]] == [None, None, GATES, None]
    assert dashboard.group(a)["speed"][0]["quality"] == speed["quality"]
    assert speed["time_to_coverage_s"] == (10 if full else None)


@pytest.mark.parametrize(
    "gates",
    [
        [],
        ["rate"],
        {},
        {"rate": -1},
        {"rate": "1"},
        {"rate": True},
        {"dr_failed": 4.1},
        {"saturation": 1.01},
        {"rate": 10**400},
        {"mpjpe_mm": float("nan")},
        {"joint_deg": None},
        {"yield": 1},
        {"rate": float("inf")},
    ],
)
def test_invalid_gates_rejected_before_replay(gates):
    with pytest.raises(ValueError, match="quality"):
        boards.boards([], gates)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("time_to_quality_s",), 42),
        (("quality", "status"), "not_reached"),
        (("quality", "next_save_s"), 10),
        (("quality", "observed_s"), 12),
        (("quality", "checks", 0, "full_nominal"), False),
        (("quality", "checks", 0, "seconds"), -2),
        (("quality", "checks", 1, "failure_floor"), True),
        (("quality", "checks", 0, "metrics", "dr_failed"), 8),
        (("quality", "checks", 1, "metrics", "mpjpe_mm"), 12),
        (("quality", "checks", 0, "metrics", "file"), "secret"),
        (("quality", "checks", 1, "metrics"), None),
        (("quality", "checks", 0, "metrics", "mpjpe_mm"), -1),
    ],
)
def test_reader_cross_checks_complete_quality_checks_against_frontier_and_final(path, value):
    data = table(save(12, dr_failed=9), save(15))
    obj = data["speedrun"][0]
    for key in path[:-1]:
        obj = obj[key]
    obj[path[-1]] = value
    with pytest.raises(ValueError, match="quality"):
        dashboard.group(data)


def test_nominal_limits_disqualify_only_the_affected_save_and_are_checked_offline():
    before = save(3, full=False, complete=False)
    later = save(10, complete=False, nominal_metrics={"mpjpe_mm": 20.5})
    data = table(before, later, save(20))
    proof = data["speedrun"][0]["quality"]
    assert proof["next_save_s"] == 3 and proof["observed_s"] == 20
    assert dashboard.group(data)["speed"][0]["quality"] == proof
    assert "nominal_metrics" not in proof["checks"][0]
    assert proof["checks"][1]["nominal_metrics"] == {"mpjpe_mm": 20.5}
    for i, metrics in [
        (0, {"mpjpe_mm": 20.5}),
        (1, {}),
        (1, {"mpjpe_mm": True}),
        (1, {"dr_failed": 1}),
        (1, {"mpjpe_mm": -1}),
        (1, {"mpjpe_mm": 15.0, "rate": 1}),
        (2, {"mpjpe_mm": 15.0}),
    ]:
        trial = deepcopy(data)
        trial["speedrun"][0]["quality"]["checks"][i]["nominal_metrics"] = metrics
        with pytest.raises(ValueError, match="quality"):
            dashboard.group(trial)


def test_changed_nominal_bound_cannot_silently_leave_a_certified_time():
    data = table(save(2, complete=False, nominal_metrics={"mpjpe_mm": 21}), save(5))
    proof = data["speedrun"][0]["quality"]
    assert proof["seconds"] == 5
    proof["checks"][0]["nominal_metrics"]["mpjpe_mm"] = 15.2
    with pytest.raises(ValueError, match="quality"):
        dashboard.group(data)


def test_ungated_publications_keep_their_shape_and_cannot_claim_quality():
    data = boards.boards([[save(10)]]) | {"scope": BONES.scope}
    s = data["speedrun"][0]
    assert "quality" not in s and "quality_status" not in report.speed_row(s)
    assert "quality" not in dashboard.group(data)["speed"][0]
    s["time_to_quality_s"] = 10
    with pytest.raises(ValueError, match="quality"):
        dashboard.group(data)


def test_proof_must_agree_with_the_independent_nominal_history():
    data = table(save(10, failed=1), save(20))
    proof = data["speedrun"][0]["quality"]
    trace = [{k: v for k, v in r.items() if k != "metrics"} for r in proof["checks"]]
    quality.match_trace(proof, trace)
    for bad in (trace[1:], list(reversed(trace)), deepcopy(trace)):
        if bad == trace:
            bad[0]["failure_floor"] = 3
        with pytest.raises(ValueError, match="quality"):
            quality.match_trace(proof, bad)


def test_quality_history_verifies_other_thresholds_and_interval_without_a_dev_file():
    data = table(save(5, failed=2), save(10))
    for field in ("milestones", "resolution_s"):
        obj = deepcopy(data)
        speed = obj["speedrun"][0]
        if field == "milestones":
            speed[field]["99.99"].update(seconds=10, observed_s=10)
        else:
            speed[field] = 9
        with pytest.raises(ValueError, match="quality"):
            dashboard.group(obj)
