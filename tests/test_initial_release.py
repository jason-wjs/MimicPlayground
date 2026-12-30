"""Preserve the results published on results/boneseed-g1-v1 at 9e75ea7.

To recompute the reference digests, run this file with the benchmarks directory
from that Git archive. The tests themselves require only the current release.
"""

import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest

METHODS = ("xmimic", "mimicnow", "partymimic")
FIRST = ("checkpoint_sha256", "policy_sha256", "seconds", "mpjpe_mm", "root_xy_cm")
T100 = ("time_to_coverage_s", "resolution_s", "t100_seconds", "t100_observed_s", "t100_status")
ADDITIONS = {"scope", "shards_loaded", "clips_loaded", "first_all_shards_update", "first_all_shards_save_s"}


def projection(root, recipe, cohort):
    """Compare all original final metrics except the superseded P99 measurements."""
    folder = root / f"{recipe}_g1_v1" / cohort
    manifest = json.loads((folder / "dataset_manifest.json").read_bytes())
    calibration = cohort == "calibration"
    seeds = (0,) if calibration else (1, 2, 3)
    names = {f"{method}-{recipe}-s{seed}" for method in METHODS for seed in seeds}

    def read_table(name):
        with (folder / name).open(newline="") as f:
            rows = [row for row in csv.DictReader(f) if row["run"] in names]
        assert len(rows) == len(names) and {row["run"] for row in rows} == names
        return {row["run"]: row for row in rows}

    fixed = read_table("fixed_budget.csv")
    times = read_table("speedrun.csv")
    evidence = {}
    for name, row in fixed.items():
        proof = manifest["runs"][name]
        if not calibration and "scope" in manifest:
            pair = proof["latency_pair"]
            assert pair["trial"] == "first" and float(row["p99_ms"]) == pair["p99_ms"][0]
            for point in proof.get("earlier_frontier", []):
                first_pass = manifest["first_passes"][name]
                assert all(point[k] == first_pass[k] for k in FIRST[:3])
        evidence[name] = {
            "run": {k: v for k, v in proof.items() if k not in ("latency_pair", "earlier_frontier")},
            "fixed": {k: v for k, v in row.items() if k not in ADDITIONS and (calibration or k != "p99_ms")},
            "speed": {k: times[name][k] for k in T100},
        }

    first = manifest.get("first_passes", {})
    if (folder / "first_passes.json").exists():
        # Original layout, before earlier policies were included in the manifest.
        old = json.loads((folder / "first_passes.json").read_bytes())
        assert all(x["failed"] == 0 and x["count"] == 129514 for x in old)
        first = {x["run"]: x for x in old}
    early = {n: {k: row[k] for k in FIRST} for n, row in first.items() if n in names}
    paired = json.loads((folder / "paired.json").read_bytes())
    return {
        "identity": {
            k: manifest[k] for k in ("protocol", "states", "fixture_sha256", "xml_sha256", "baseline")
        },
        "evidence": evidence,
        "first": early,
        "pairs": {k: paired[k] for k in ("xmimic", "mimicnow")},
    }


def digest(record):
    data = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


COHORTS = [
    ("official", "calibration", 0, "00e49d09921dee7643f5e35adde7bee231c970ed81c72b50076ab2ee14cd30cc"),
    ("official", "comparison", 2, "33650d927deee0efc1256a57cb5e7d61b7bd42ac2b3be50c1850ce314abc8114"),
    ("budget30", "comparison", 6, "135c3164d2dd5aa9f2a5f27c5171b744245cc95f375b6160fb69c6387fa0c4da"),
]


@pytest.mark.parametrize("recipe,cohort,passes,expected", COHORTS)
def test_first_release_policies_and_final_metrics_survive_the_four_method_comparison(
    recipe, cohort, passes, expected
):
    record = projection(Path(__file__).resolve().parents[1] / "benchmarks", recipe, cohort)
    assert len(record["first"]) == passes
    assert digest(record) == expected


if __name__ == "__main__":
    for recipe, cohort, _, _ in COHORTS:
        print(recipe, cohort, digest(projection(Path(sys.argv[1]), recipe, cohort)))
