"""Only matching complete replays can annotate the published random-draw panel."""

import json
from pathlib import Path

import pytest

from mimicplayground import dashboard
from mimicplayground.compare import read

SOURCE = Path(__file__).resolve().parents[1] / "benchmarks/g1_dev_v1/full323k.json"


def test_bones_overlap_table_accounts_for_every_measurement_on_the_same_motions():
    root = SOURCE.parents[1] / "cpu_replay_v1"
    doc = (root / "README.md").read_text()
    table = doc.split("| Pairs with a difference |", 1)[1].split("\n\n", 1)[0]
    all_observations = []
    for recipe in ("Official", "Budget30"):
        data = read(root / f"subsets/bones-{recipe.lower()}.json")
        assert len(data["runs"]) == 12
        labels = {"nominal": "Nominal", "delay20": "Delay", "dr": "Randomized"}
        for p, label in labels.items():
            measures = [r["profiles"][p] for r in data["runs"]]
            all_observations.extend(measures)
            assert all(not any(m[k] for k in ("subset_only", "full_only", "step_changes")) for m in measures)
            assert sum(m["both_passed"] + m["both_failed"] for m in measures) == 6144
            counts = [sum(m[k] for m in measures) for k in ("changed", "both_failed", "outside_failed")]
            maxima = [max(m[k] for m in measures) for k in ("max_mpjpe_delta_mm", "max_root_delta_cm")]
            assert (
                f"| {recipe} | {label} | {counts[0]:,} | {counts[1]:,} | {counts[2]:,} | "
                f"{maxima[0]:.4f} | {maxima[1]:.4f} |"
            ) in table
    assert [sum(m[k] for m in all_observations) for k in ("changed", "both_failed", "outside_failed")] == [
        1137,
        211,
        58265,
    ]


def example():
    data = read(SOURCE)
    row = next(
        r for r in data["runs"] if r["method"] == "xmimic" and r["recipe"] == "official" and r["seed"] == 1
    )
    record = {
        **{k: row[k] for k in ("method", "recipe", "seed", "checkpoint_sha256", "policy_sha256")},
        "seconds": row["checkpoint_s"],
        "subset_count": 512,
        "full_count": 323439,
        "subset_batch": 48,
        "full_batch": 96,
        "missing_metadata": ["numpy"],
        "profiles": {
            "nominal": {
                "both_failed": 0,
                "both_passed": 512,
                "full_only": 0,
                "subset_only": 0,
                "outside_failed": 55,
                "step_changes": 0,
                "changed": 1,
                "max_mpjpe_delta_mm": 0.0001,
                "max_root_delta_cm": 0,
            }
        },
        "file": "PRIVATE",
    }
    return {
        **{k: data[k] for k in ("protocol", "xml_sha256", "fixture_sha256", "mujoco", "ort")},
        "diagnostic_only": True,
        "schema": "g1-subset-check-v1",
        "reference": "nominal",
        "subset": "dev",
        "runs": [record],
    }


def test_subset_overlap_links_only_to_the_tested_profile(tmp_path):
    path = tmp_path / "check.json"
    doc = example()
    path.write_text(json.dumps(doc))
    (group,) = dashboard.dev_groups([SOURCE], subset_checks=[path])
    pairs = [
        s["agreement"] for r in group["runs"] for s in r.get("sampling", {}).values() if "agreement" in s
    ]
    assert len(pairs) == 1
    assert pairs[0]["changed"] == 1 and pairs[0]["outside_failed"] == 55
    assert "PRIVATE" not in json.dumps(group)
    with pytest.raises(ValueError):
        dashboard.dev_groups([SOURCE], subset_checks=[path, path])
    with pytest.raises(ValueError):
        dashboard.dev_groups([], subset_checks=[path])


@pytest.mark.parametrize(
    "field,value",
    [
        ("protocol", "different"),
        ("fixture_sha256", "f" * 64),
        ("diagnostic_only", False),
        ("reference", "final"),
        ("subset", "screen"),
        ("policy_sha256", "a" * 64),
        ("checkpoint_sha256", "b" * 64),
        ("seed", True),
        ("seconds", 1),
        ("full_count", 129514),
        ("subset_count", 4096),
        ("subset_batch", 0),
        ("changed", 0),
        ("both_passed", 511),
        ("both_failed", True),
        ("outside_failed", 54),
        ("step_changes", 2),
        ("max_root_delta_cm", -0.3),
        ("max_mpjpe_delta_mm", float("nan")),
        ("missing_metadata", ["private path"]),
    ],
)
def test_unmatched_or_impossible_agreement_counts(tmp_path, field, value):
    doc = example()
    row = doc["runs"][0]
    target = doc if field in doc else row if field in row else row["profiles"]["nominal"]
    target[field] = value
    path = tmp_path / "check.json"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        dashboard.dev_groups([SOURCE], subset_checks=[path])
