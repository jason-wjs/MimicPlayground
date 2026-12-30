"""Exercise the explorer with a published pair and synthetic three-save and source partitions."""

import json
from pathlib import Path

import numpy as np
import pytest

from mimicplayground import dashboard, progress_view
from mimicplayground.failure_timing import SOURCES
from mimicplayground.nominal_progress import population

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"
DEV = ROOT / "g1_dev_v1/bones129k.json"
PAIR = ROOT / "g1_curves_v1/nominal/xm-bones-covered.json"


def view(path):
    ranked = {}
    dashboard.load_group(ROOT / "budget30_g1_v1/comparison.json", ranked=ranked)
    (group,) = dashboard.dev_groups([DEV], ranked=ranked, nominal_progress=[path])
    return group["progress"][0]


def test_comparison_position_is_not_a_save_number():
    points = [[{"save": 2}], [{"save": 2}], [{"save": 2}]]
    names = ["First pass", "Earlier save", "Earlier save"]
    assert progress_view.save_label(names, points, 0) == "Save 2"
    points[0][0]["save"] = 4
    assert progress_view.save_label(names, points, 0) == "Earlier saves"
    assert progress_view.save_label(["First pass"] * 3, points, 0) == "First pass"


def test_public_pair_uses_the_three_actual_first_passes():
    d = view(PAIR)
    assert d["method"] == "xmimic" and d["recipe"] == "budget30"
    assert d["seeds"] == [1, 2, 3]
    assert d["labels"] == ["First pass", "Last save"]
    assert d["all"]["better_seed_counts"] == [909, 3322, 13677, 111606]
    assert d["times"][1] == pytest.approx([112.983292, 1786.985760])
    assert "sha256" not in json.dumps(d)


@pytest.mark.parametrize(
    "what",
    [
        "time",
        "save",
        "runtime",
        "last",
        "first",
        "nonfinite",
        "failure",
        "loss",
        "same",
        "frequency",
        "directions",
        "mean",
        "duplicate",
        "order",
        "extra",
        "method",
        "repeat",
    ],
)
def test_reject_progress_inconsistent_with_the_export_or_public_counts(tmp_path, what):
    d = json.loads(PAIR.read_bytes())
    a = d["all"]
    row = a["runs"][0]
    first, last = d["series"][0]
    if what == "time":
        first["seconds"] += 1
    elif what == "save":
        first["save"] = True
    elif what == "runtime":
        d["mujoco"] = "other"
    elif what in ("last", "first"):
        (last if what == "last" else first)["policy_sha256"] = "a" * 64
    elif what == "nonfinite":
        row["mpjpe_mm"][0] = float("inf")
    elif what == "failure":
        row["failed"][0] = 1
    elif what == "loss":
        row["lost"][0] = 1
    elif what == "same":
        a["always_worse"] += 1
    elif what == "frequency":
        a["better_seed_counts"][1] -= 1
        a["better_seed_counts"][2] += 1
    elif what == "directions":
        row["directions"][0] -= 1
    elif what == "mean":
        a["root_xy_cm"][0] += 1
    elif what == "duplicate":
        d["series"][1] = d["series"][0]
    elif what == "order":
        d["series"].reverse()
    elif what == "extra":
        row["ids"] = [7]
    elif what == "method":
        first["method"] = "unregistered"
    elif what == "repeat":
        with pytest.raises(ValueError):
            dashboard.dev_groups([DEV], nominal_progress=[PAIR, PAIR])
        return
    path = tmp_path / "data.json"
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        view(path)


def test_partial_seed_three_points_and_no_common_motions(tmp_path):
    data = json.loads(PAIR.read_bytes())
    source = json.loads(DEV.read_bytes())
    a, b = data["series"][0]
    data["series"] = [[dict(a, save=1, seconds=1), dict(a, save=2, seconds=2), dict(b, save=3, seconds=3)]]
    for s in data["series"][0]:
        s["saves"] = 3
    run = next(
        r for r in source["runs"] if (r["method"], r["recipe"], r["seed"]) == ("xmimic", "budget30", 1)
    )
    source["runs"] = [run]
    run.pop("subset_costs")
    run.pop("gpu_samples")
    run.update(saved=3, checkpoint_s=3)
    values = np.ones((1, 3, 129514, 2))
    values[0, :, :, 0] = np.array([4, 2, 3])[:, None]
    flags = np.zeros(values.shape[:-1], bool)

    def check():
        run["nominal_trace"] = [
            {"seconds": i + 1, "full_nominal": True, "failure_floor": n}
            for i, n in enumerate(data["all"]["runs"][0]["failed"])
        ]
        dev, series = tmp_path / "dev.json", tmp_path / "test.json"
        dev.write_text(json.dumps(source))
        series.write_text(json.dumps(data))
        (group,) = dashboard.dev_groups([dev], nominal_progress=[series])
        return group["progress"][0]["all"]

    flags[0, 0, 0] = True
    data["all"] = population(flags, values)
    assert check()["first_fraction"] == 2
    data["all"]["minimum_mm"]["2"] = [1, 0]
    with pytest.raises(ValueError):
        check()
    data["all"] = population(flags, values)
    data["all"]["first_fraction"] = 1
    with pytest.raises(ValueError):
        check()
    flags[0, 0, :] = True
    data["all"] = population(flags, values)
    assert check()["first_fraction"] is None


def test_full_source_errors_use_the_number_of_shared_completions(tmp_path):
    source = json.loads((ROOT / "g1_dev_v1/full323k.json").read_bytes())
    picks = []
    counts = [n for n, _ in SOURCES.values()]
    flags = np.zeros((1, 2, sum(counts)), bool)
    for i, recipe in enumerate(("official", "budget30")):
        run = next(
            r for r in source["runs"] if (r["method"], r["recipe"], r["seed"]) == ("xmimic", recipe, 3)
        )
        picks.append(
            {k: run[k] for k in ("recipe", "method", "seed", "checkpoint_sha256", "policy_sha256")}
            | {
                "save": run["saved"],
                "saves": run["saved"],
                "seconds": run["checkpoint_s"],
                "stage": "nominal",
            }
        )
        run.pop("subset_costs", None)
        run["nominal_trace"][-1].update(full_nominal=True, failure_floor=64)
        flags[0, i, :64] = True
    source["runs"] = [r for r in source["runs"] if r["method"] == "xmimic" and r["seed"] == 3]
    values = np.ones((*flags.shape, 2))
    values[:, :, counts[0] :] = 3
    data = {k: source[k] for k in ("protocol", "scope", "fixture_sha256", "xml_sha256", "ort", "mujoco")}
    data.update(
        schema="g1-nominal-progress-v1",
        diagnostic_only=True,
        series=[picks],
        all=population(flags, values),
        sources={},
    )
    start = 0
    for source_key, (count, _) in SOURCES.items():
        span = slice(start, start + count)
        data["sources"][source_key] = population(flags[:, :, span], values[:, :, span])
        start += count
    dev, path = tmp_path / "dev.json", tmp_path / "progress.json"
    dev.write_text(json.dumps(source))

    def check():
        path.write_text(json.dumps(data))
        (group,) = dashboard.dev_groups([dev], nominal_progress=[path])
        return group["progress"][0]

    assert check()["labels"] == ["Official", "Budget30"]
    assert check()["sources"]["bones_seed"]["common"] == 129450
    for row in [data["all"], *data["all"]["runs"]]:
        row["root_xy_cm"][0] += 0.1
    with pytest.raises(ValueError):
        check()
