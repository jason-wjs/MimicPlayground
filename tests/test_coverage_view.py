"""Only checked subset work may accompany a development trace."""

import json
from itertools import combinations
from pathlib import Path

import pytest

from mimicplayground import coverage_view, dashboard
from mimicplayground.catalog import BONES, FULL
from mimicplayground.compare import read
from mimicplayground.dashboard import _nominal_evidence

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"


def example():
    dataset = read(ROOT / "g1_dev_v1/full323k.json")
    audit = read(ROOT / "cpu_replay_v1/screening/full-xm-budget30-s3-round2.json")
    (row,) = [p for p in dataset["runs"] if all(p[k] == audit[k] for k in ("method", "recipe", "seed"))]
    # Reconstruct the trace as observed for the two-round screening snapshot.
    row["nominal_trace"] = [
        p | {"full_nominal": False, "failure_floor": int(i < 47)} for i, p in enumerate(row["nominal_trace"])
    ]
    row["subset_costs"] = audit["subset_costs"]
    return row


def test_distinct_saves_and_repeated_rounds_have_different_counts():
    row = example()
    row["subset_costs"]["dev"]["path"] = "/private/motion"
    result = _nominal_evidence(row, FULL)
    data = result["subset_costs"]
    assert data["witness"]["replays"] == 85 and data["witness"]["saves"] == 66
    assert data["witness"]["unique_exclusions"]["100"] == 47
    assert data["witness"]["unique_exclusions"]["99.99"] == 0
    assert "/private" not in json.dumps(result)
    assert result["coverage"]["100"]["unresolved"] == 19
    row.pop("subset_costs")
    assert "subset_costs" not in _nominal_evidence(row, FULL)


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.pop("nominal_trace"),
        lambda r: r["subset_costs"].update(latency={}),
        lambda r: r["subset_costs"]["quick"].update(clip_replays=1),
        lambda r: r["subset_costs"]["witness"].update(steps=1),
        lambda r: r["subset_costs"]["witness"].update(saves=67),
        lambda r: r["subset_costs"]["witness"].update(replays=65),
        lambda r: r["subset_costs"]["witness"].update(min_workers=2),
        lambda r: r["subset_costs"]["witness"].update(replay_s=float("nan")),
        lambda r: r["subset_costs"]["dev"].update(saves=True),
        lambda r: r["subset_costs"]["dev"].update(replays=2),
        lambda r: r["subset_costs"]["dev"]["unique_exclusions"].update({"100": 1}),
        lambda r: r["subset_costs"]["witness"]["unique_exclusions"].update({"99.99": 1}),
        lambda r: r["subset_costs"]["witness"]["unique_exclusions"].update({"100": -1}),
        lambda r: r["subset_costs"]["witness"]["unique_exclusions"].pop("99"),
        lambda r: r["nominal_trace"][0].update(full_nominal=True),
    ],
)
def test_reject_invalid_or_unsupported_cost_totals(change):
    row = example()
    change(row)
    with pytest.raises(ValueError):
        _nominal_evidence(row, FULL)


def test_uniform_draw_matches_every_subset_of_a_small_library():
    for size in range(1, 10):
        for failed in range(size + 1):
            first = None
            for draw in range(1, size + 1):
                observed = [min(group) < failed for group in combinations(range(size), draw)]
                misses, total = coverage_view.miss_counts(size, failed, draw)
                assert misses * len(observed) == observed.count(False) * total
                if first is None and 20 * sum(observed) >= 19 * len(observed):
                    first = draw
            assert coverage_view.draw_95(size, failed) == first


def test_sampling_boundary_and_rare_failures():
    assert coverage_view.draw_95(20, 1) == 19
    assert coverage_view.draw_95(BONES.clips, 1) == 123039
    assert coverage_view.draw_95(FULL.clips, 0) is None
    assert coverage_view.draw_95(FULL.clips, FULL.clips) == 1
    for bad in (-1, BONES.clips + 1, 0.01, True):
        with pytest.raises(ValueError):
            coverage_view.draw_95(BONES.clips, bad)


def test_uniform_draw_ignores_incomplete_screens_and_foreign_estimates(tmp_path):
    source = read(ROOT / "g1_dev_v1/full323k.json")
    row = next(
        r for r in source["runs"] if r["method"] == "xmimic" and r["recipe"] == "official" and r["seed"] == 1
    )
    source["runs"] = [row]
    row["sampling"] = {"dr": "PRIVATE"}
    path = tmp_path / "dev.json"
    path.write_text(json.dumps(source))
    record = dashboard.dev_groups([path])[0]["runs"][0]
    assert set(record["sampling"]) == {"nominal"}
    plan = record["sampling"]["nominal"]
    assert plan["failed"] == 55 and plan["count"] == 323439
    assert plan["probability"]["512"] == pytest.approx(0.08345, abs=0.0001)
    assert plan["probability"]["32"] < plan["probability"]["512"] < plan["probability"]["4096"]
    row["nominal_trace"][-1]["full_nominal"] = False
    path.write_text(json.dumps(source))
    assert "sampling" not in dashboard.dev_groups([path])[0]["runs"][0]


def test_full_result_needed_for_each_stress_condition():
    profiles = {"nominal": {"failed": 0}, "delay20": {"failed": 1}, "dr": {"failed": 8}}
    full = {"count": BONES.clips, "nominal": {"failed": 0}, "delay20": {"failed": 1}, "dr": {"failed": 200}}
    row = {"profiles": profiles, "matched_full": full}
    sample = coverage_view.sampling(row, BONES)["sampling"]
    assert sample["nominal"]["draw_95"] is None and not any(sample["nominal"]["probability"].values())
    assert sample["delay20"]["probability"]["512"] == 512 / BONES.clips
    assert sample["dr"]["probability"]["512"] > sample["delay20"]["probability"]["512"]
    with pytest.raises(ValueError, match="library size"):
        coverage_view.sampling(row, FULL)
    for bad in (7, BONES.clips - 503):
        full["dr"]["failed"] = bad
        with pytest.raises(ValueError, match="development observations"):
            coverage_view.sampling(row, BONES)
