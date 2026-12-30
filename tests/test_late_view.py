"""Only verified bucket counts reach the explorer's checkpoint timeline."""

import json

import pytest

from mimicplayground import dashboard
from mimicplayground.failure_timing import ENVIRONMENT
from tools.late_failures import history


def test_release_only_pairs_nominal_progress_with_late_followups(tmp_path):
    group = tmp_path / "official_g1_v1"
    group.mkdir()
    (group / "comparison.json").touch()
    curves = tmp_path / "g1_curves_v1"
    history = curves / "checks" / "mn-late-failures.json"
    progress = curves / "nominal" / "mn-bones-covered.json"
    for path in (history, progress):
        path.parent.mkdir(parents=True)
        path.touch()
    (history.parent / "xm-earlier-references.json").touch()
    pair = history.parent / "xm-mn-shared-gains.json"
    pair.touch()
    assert dashboard.release_inputs(tmp_path)["nominal_progress"] == [progress, history, pair]


@pytest.fixture
def example():
    environment = dict.fromkeys(ENVIRONMENT, "runtime")
    item = {
        "method": "example",
        "recipe": "budget30",
        "seeds": [1, 2],
        "labels": ["First pass", "Last save"],
    }
    study = dict(
        environment,
        schema="g1-late-failures-v1",
        diagnostic_only=True,
        method="example",
        recipe="budget30",
        reference_seed=2,
        reference_policy_sha256="a" * 64,
        first_pass=2,
        last_save=5,
        targets=2,
        runs=[],
    )
    series = []
    dev = dict(environment, runs=[])
    for seed, failures in [(1, [{1}, set(), set(), set()]), (2, [set(), {1}, {2}, {1, 2}])]:
        summary, changes = history({1, 2}, failures)
        trace = [{"seconds": seed, "failure_floor": 10, "full_nominal": False}]
        timeline = []
        for pos, change in enumerate(changes, 2):
            full = pos in (2 if seed == 2 else 3, 5)
            point = {
                "save": pos,
                "seconds": pos * 10 + seed,
                "stage": "batch" if not full else "final" if pos == 5 else "nominal",
                "policy_sha256": "a" * 64,
                "checkpoint_sha256": "b" * 64,
            }
            timeline.append(point | change)
            trace.append(
                {
                    "seconds": point["seconds"],
                    "full_nominal": full,
                    "failure_floor": change["failed"] or int(not full),
                }
            )
        series.append([timeline[0 if seed == 2 else 1].copy(), timeline[-1].copy()])
        dev["runs"].append({"method": "example", "recipe": "budget30", "seed": seed, "nominal_trace": trace})
        study["runs"].append(dict(summary, seed=seed, timeline=timeline))
    return study, [(item, dict(environment, series=series), dev)]


def test_only_public_timing_and_counts_survive(example):
    from mimicplayground.late_view import attach

    data, refs = example
    data["runs"][0]["timeline"][2]["private"] = "example/file"
    attach(data, refs)
    result = refs[0][0]["late"]
    assert result["reference_seed"] == 2
    assert result["targets"] == 2
    assert [r["ever_recovered"] for r in result["runs"]] == [1, 1]
    assert [p["failed"] for p in result["runs"][1]["timeline"]] == [0, 1, 1, 2]
    assert all(k not in json.dumps(result) for k in ("private", "example/file", "sha256", "runtime"))
    with pytest.raises(ValueError):
        attach(data, refs)


@pytest.mark.parametrize(
    "case",
    [
        "source",
        "duplicate",
        "target",
        "stage",
        "save",
        "time",
        "digest",
        "first",
        "last",
        "lost",
        "recovered",
        "ever",
        "hist",
        "suffix",
        "seed",
        "bound",
    ],
)
def test_reject_inconsistent_targeted_checks(example, case):
    from mimicplayground.late_view import attach

    data, refs = example
    row = data["runs"][1]
    timeline = row["timeline"]
    if case == "source":
        data["xml_sha256"] = "other"
    elif case == "duplicate":
        refs.append(refs[0])
    elif case == "target":
        data["targets"] += 1
    elif case == "stage":
        timeline[1]["stage"] = "final"
    elif case == "save":
        timeline[2]["save"] = 5
    elif case == "time":
        timeline[2]["seconds"] += 1
    elif case == "digest":
        timeline[0]["checkpoint_sha256"] = "c" * 64
    elif case == "first":
        data["first_pass"] = 3
    elif case == "last":
        data["reference_policy_sha256"] = "e" * 64
    elif case == "lost":
        timeline[2]["lost"] += 1
    elif case == "recovered":
        timeline[1]["recovered"] = False
    elif case == "ever":
        row["ever_recovered"] = 0
    elif case == "hist":
        row["failed_saves"][2] += 1
    elif case == "suffix":
        timeline[-1]["suffix_start"] = 0
    elif case == "seed":
        row["seed"] = 1
    elif case == "bound":
        timeline[1]["first_failure"] = 3
    with pytest.raises(ValueError):
        attach(data, refs)
