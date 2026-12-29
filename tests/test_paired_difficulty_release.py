"""The reference diagnostics must follow the exact published Stage 1 cohort."""

import json
import math
from pathlib import Path

from mimicplayground.data import sha
from mimicplayground.paired_results import OUTCOMES
from mimicplayground.robots import ROBOTS

FOLDER = Path(__file__).resolve().parents[1] / "benchmarks/paired304k_v1"


def test_reference_groups_match_verified_cross_seed_counts():
    file = FOLDER / "stage1.json"
    trial = json.loads(file.read_bytes())
    data = json.loads((FOLDER / "diagnostics/difficulty.json").read_bytes())
    counts = trial["across_seeds"]["counts"]
    n = len(OUTCOMES) * len(data["seeds"])
    assert data["diagnostic_only"] is True and data["schema"] == "paired-difficulty-v1"
    assert data["cohort_sha256"] == sha(file)
    assert data["seeds"] == trial["across_seeds"]["seeds"]
    assert data["source_sha256"] == trial["source_sha256"]
    assert data["replays_per_clip"] == n
    groups = data["groups"]
    assert set(groups) == {"all", "none", "mixed"}
    assert groups["all"]["clips"] == trial["common_completed"] == counts.get("1" * n, 0)
    assert groups["none"]["clips"] == counts.get("0" * n, 0)
    assert sum(g["clips"] for g in groups.values()) == trial["clips"]
    zero = groups["all"]["incomplete"]
    assert zero["count"] == 0 and zero["median_fraction"] is None
    assert groups["none"]["incomplete"]["count"] == groups["none"]["clips"] * n
    assert sum(g["incomplete"]["count"] for g in groups.values()) == sum(
        key.count("0") * c for key, c in counts.items()
    )
    assert sum(g["incomplete"]["numerical_stops"] for g in groups.values()) == sum(
        v["numerical_stops"] for row in trial["runs"] for v in row["profiles"].values()
    )
    for group in groups.values():
        assert set(group["native_medians"]) == {r.alias for r in ROBOTS}
        for values in group["native_medians"].values():
            if not group["clips"]:
                assert values is None
                continue
            assert all(math.isfinite(x) for x in values.values())
            assert values["duration_s"] > 0
            assert values["drop_m"] >= 0 and values["initial_height_m"] >= values["min_height_m"]
            assert min(values["speed_p99_mps"], values["initial_peak_speed_mps"]) >= 0
