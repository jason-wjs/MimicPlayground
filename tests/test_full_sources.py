"""Source-level transfer uses equal source weights and drops missing support explicitly."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.scaling_g1_v1 import build


def example():
    motions = [
        {"subset": "100style" if i < 2 else "motion_decode", "source_sha256": f"private-{key}"}
        for i, key in enumerate("aabcde")
    ]
    trials = {}
    for seed in (0, *build.SEEDS):
        for scope in build.SCOPES:
            for profile in build.PROFILES:
                rows = {}
                for i, delta in enumerate((-2, -8, 1, (4 if seed == 3 else -5), 0, -30)):
                    # A fifth source lacks a six-policy success. An unrelated calibration
                    # failure must never disqualify the whole sample.
                    failed = seed == 0 or seed == 3 and scope == "bones129k" and i == 5
                    value = 100 + (delta if scope == "full323k" else 0)
                    rows[i] = {profile: {"failed": failed, "mpjpe_mm": value, "root_xy_cm": 200 - value}}
                trials["xmimic", "official", seed, scope, profile] = {}, rows
    return motions, trials


def test_window_counts_do_not_change_source_weight_or_impute_missing_sources():
    result = build.sources(*example())
    assert result["schema"] == "scaling-g1-sources-v1" and result["diagnostic_only"]
    assert len(result["rows"]) == 3 * len(build.PROFILES)
    assert "private-" not in json.dumps(result)
    row = next(r for r in result["rows"] if r["subset"] == "all" and r["profile"] == "nominal")
    assert row["total_sources"] == 5 and row["shared_sources"] == 4
    assert row["total_clips"] == 6 and row["shared_clips"] == 5
    assert row["bones_failed"] == 1 and row["full_failed"] == 0
    pose = row["mpjpe_mm"]
    assert pose["improved"] == 2 and pose["unchanged"] == pose["worsened"] == 1
    assert pose["improved_all_seeds"] == pose["worsened_all_seeds"] == 1
    assert pose["mean_delta"] == pytest.approx((-5 + 1 - 2 + 0) / 4)
    assert pose["median_delta"] == -1
    assert pose["seed_deltas"] == pytest.approx([-2.25, -2.25, 0])
    assert pose["leave_one_out"] == pytest.approx([-7 / 3, -1 / 3])
    assert row["root_xy_cm"]["mean_delta"] == -pose["mean_delta"]
    one = next(r for r in result["rows"] if r["subset"] == "100style")
    assert one["shared_sources"] == 1 and one["mpjpe_mm"]["leave_one_out"] is None


def test_no_shared_success_does_not_indicate_a_tie():
    motions, trials = example()
    for row in trials["xmimic", "official", 1, "full323k", "dr"][1].values():
        row["dr"]["failed"] = True
    result = build.sources(motions, trials)
    invalid = [r for r in result["rows"] if r["profile"] == "dr"]
    assert len(invalid) == 3
    assert all(
        r["shared_sources"] == 0 and r["mpjpe_mm"] is None and r["root_xy_cm"] is None for r in invalid
    )
    trials.pop(("xmimic", "official", 2, "full323k", "dr"))
    with pytest.raises(ValueError, match="complete"):
        build.sources(motions, trials)


def test_effects_agree_with_source_weighted_errors_on_the_same_six_policy_support():
    import runpy

    examples = runpy.run_path(str(Path(__file__).with_name("test_full_long3600.py")))
    motions, trials, _, _ = examples["_trials"]((1, 2, 3), ())
    matched = build.summarize(motions, trials)["matched"]
    source = build.sources(motions, trials)
    for row in source["rows"]:
        if row["subset"] != "all":
            continue
        a, b = [m for m in matched if m["profile"] == row["profile"]]
        assert row["total_clips"] == 296 and row["total_sources"] == 149
        assert row["shared_clips"] == a["clips"] == b["clips"]
        assert row["shared_sources"] == a["source_groups"] == b["source_groups"]
        pose = row["mpjpe_mm"]
        assert pose["improved"] == pose["improved_all_seeds"] == row["shared_sources"]
        assert pose["mean_delta"] == pytest.approx(b["mean_source_mpjpe_mm"] - a["mean_source_mpjpe_mm"])
