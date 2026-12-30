"""Exercise both choices of reference on exactly the same completed motions."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from mimicplayground import recipe_strata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import earlier_references as study


def test_published_overlap_reproduces_both_prior_comparisons():
    root = Path(__file__).resolve().parents[1] / "benchmarks"
    result = json.loads((root / "g1_curves_v1/checks/xm-earlier-references.json").read_bytes())
    changes = json.loads((root / "g1_curves_v1/nominal/xm-bones-covered.json").read_bytes())
    recipes = json.loads((root / "g1_recipe_pairs_v1/consistency/xm.json").read_bytes())
    assert result["diagnostic_only"] and result["method"] == "xmimic"
    assert result["policies_sha256"] == recipes["policies_sha256"]
    assert result["first_passes"] == [s[0] for s in changes["series"]]
    assert result["first_pass"] == {"common": 129514, "minimum_mm": changes["all"]["minimum_mm"]}
    assert result["official"] == {
        "common": 129512,
        "minimum_mm": recipes["profiles"]["nominal"]["minimum_mm"],
    }
    assert result["common"] == 129512
    assert result["both"] == {"1": [77530, 234], "2": [39699, 111], "5": [2622, 23]}
    assert result["root_direction"] == {"lower_mpjpe": [1385, 1182, 55], "higher_mpjpe": [4, 15, 4]}
    assert [sum(result["root_direction"][k]) for k in ("lower_mpjpe", "higher_mpjpe")] == result["both"]["5"]
    groups = result["duration_height"]
    recipe_strata.verify(groups, 129514, result["common"], result["both"]["5"])
    assert recipe_strata.margins(groups) == {
        "height": [[5788, 5788, 687, 13], [6931, 6931, 234, 2], [116770, 116768, 1701, 8], [25, 25, 0, 0]],
        "duration": [
            [50865, 50864, 659, 7],
            [56922, 56921, 1424, 14],
            [18194, 18194, 464, 2],
            [3533, 3533, 75, 0],
        ],
    }


def test_mimicnow_nine_policy_check_preserves_the_two_different_denominators():
    root = Path(__file__).resolve().parents[1] / "benchmarks"
    result = json.loads((root / "g1_curves_v1/checks/mn-earlier-references.json").read_bytes())
    changes = json.loads((root / "g1_curves_v1/nominal/mn-bones-covered.json").read_bytes())
    recipes = json.loads((root / "g1_recipe_pairs_v1/consistency/mn.json").read_bytes())
    assert result["diagnostic_only"] and result["method"] == "mimicnow"
    assert result["policies_sha256"] == recipes["policies_sha256"]
    assert result["first_passes"] == [s[0] for s in changes["series"]]
    assert result["first_pass"] == {"common": 129511, "minimum_mm": changes["all"]["minimum_mm"]}
    assert result["official"] == {
        "common": 129507,
        "minimum_mm": recipes["profiles"]["nominal"]["minimum_mm"],
    }
    assert result["common"] == 129507
    assert result["both"] == {"1": [9192, 180], "2": [3675, 39], "5": [1066, 7]}
    assert result["root_direction"] == {"lower_mpjpe": [619, 438, 9], "higher_mpjpe": [1, 6, 0]}
    groups = result["duration_height"]
    recipe_strata.verify(groups, 129514, result["common"], result["both"]["5"])
    assert recipe_strata.margins(groups)["height"][0] == [5788, 5786, 936, 3]


def test_threshold_is_required_against_both_references_and_in_every_seed():
    failed = np.zeros((3, 3, 10), bool)
    failed[0, 0, 0] = failed[1, 1, 1] = failed[2, 2, 2] = True
    errors = np.full((*failed.shape, 2), 10.0)
    # First five rise by at least 5 mm. The next five fall by 5 mm.
    errors[:, 2, :5, 0] += 5
    errors[:, 2, 5:, 0] -= 5
    errors[0, 0, 3, 0] += 0.1
    errors[1, 1, 5, 0] -= 2
    errors[:, 2, 4, 1] -= 1
    errors[:, 2, 6, 1] += 1
    errors[:, 2, 7, 1] -= 1
    errors[0, 0, 7, 1] = 9
    errors[:, 2, 8, 1] -= 2
    indices = np.array([0] * 5 + [15] * 5)
    result = study.summarize(failed, errors, indices)
    assert result["common"] == 7
    assert result["official"]["common"] == result["first_pass"]["common"] == 8
    assert result["official"]["minimum_mm"]["5"] == [5, 2]
    assert result["first_pass"]["minimum_mm"]["5"] == [4, 3]
    assert result["both"] == {"1": [5, 2], "2": [5, 2], "5": [4, 1]}
    assert result["root_direction"] == {"lower_mpjpe": [1, 2, 1], "higher_mpjpe": [1, 0, 0]}
    by_height = recipe_strata.margins(result["duration_height"])["height"]
    assert by_height[0] == [5, 2, 0, 1]
    assert by_height[3] == [5, 5, 4, 0]


def test_empty_population_has_no_improvement_in_either_direction():
    flags = np.ones((3, 3, 2), bool)
    result = study.summarize(flags, np.zeros((*flags.shape, 2)), np.zeros(2, int))
    assert not result["common"] and result["both"]["5"] == [0, 0]


@pytest.mark.parametrize(
    "bad",
    [
        "stage",
        "seconds",
        "checkpoint_sha256",
        "policy_sha256",
        "recipe",
        "seed",
        "failed",
        "method",
        "save",
        "saves",
    ],
)
def test_different_save_or_number_of_failures_cannot_reuse_a_report(bad):
    policy = {"method": "xmimic", "seed": 2, "recipe": "budget30", "failed": 0, "seconds": 50}
    manifest = {"runs": {"this": {"checkpoint_sha256": "c" * 64, "policy_sha256": "p" * 64}}}
    proof = manifest["runs"]["this"]
    row = policy | {"run": "this"}
    stamp = (
        {k: row[k] for k in ("method", "seed", "recipe", "seconds")}
        | proof
        | {"stage": "final", "save": 6, "saves": 6}
    )
    study.require_policy(stamp, 0, (manifest, row, proof), False)
    if bad != "failed":
        stamp[bad] = 4
    with pytest.raises(ValueError):
        study.require_policy(stamp, int(bad == "failed"), (manifest, row, proof), False)
