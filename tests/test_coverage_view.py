"""Only checked subset work may accompany a development trace."""

import json
from pathlib import Path

import pytest

from mimicplayground.catalog import FULL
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
