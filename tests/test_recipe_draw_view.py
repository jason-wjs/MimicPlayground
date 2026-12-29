import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from mimicplayground import (
    dashboard,
    recipe_consistency,
    recipe_draws,
    recipe_pairs,
)
from mimicplayground import recipe_draw_view as view

ROOT = Path(__file__).parents[1] / "benchmarks"


@pytest.fixture
def sample():
    ranked = {}
    groups = [
        dashboard.load_group(ROOT / f"{tag}_g1_v1/comparison.json", ranked=ranked)
        for tag in ("official", "budget30")
    ]
    folder = ROOT / "g1_recipe_pairs_v1"
    recipe_pairs.attach(sorted(folder.glob("xm-s*.json")), ranked)
    recipe_consistency.attach([folder / "consistency/xm.json"], ranked, groups)
    policies, digest = recipe_consistency._policies(ranked, "bones129k", "xmimic")
    source = policies[0][0]
    result = np.full((3, 2150), "N")
    result[:, :1500:2] = "Y"
    result[0, :8] = "U"
    result[:, 1:4:2] = "U"
    return ranked, {
        "schema": recipe_draws.SCHEMA,
        "scope": "bones129k",
        "method": "xmimic",
        "policies_sha256": digest,
        "sample": {
            "common": 129455,
            "pairs": 1075,
            "pairs_sha256": "c" * 64,
            "steps_per_policy": 730000,
            "steps": {"median": 0, "p95": 0, "max": 0},
            "height_mm": {"median": 0, "p95": 2, "max": 3},
        },
        "runtime": {
            **{k: source[k] for k in ("ort", "mujoco", "xml_sha256")},
            "numpy": "2.4.0",
            "implementation": {k: "d" * 64 for k in view.FILES},
        },
        "repeat": {
            "classifications": [[1075, 0, 0], [0, 1075, 0]],
            "exact": 12900,
            "failures": [0] * 6,
            "max_abs_mm": 0.0,
            "p95_abs_mm": 0.0,
        },
        "failures": [[8, 0, 0, 2, 0, 1], [0, 2, 1, 0, 1, 0], [2, 0, 0, 0, 0, 0]],
        **recipe_draws.frequencies(result),
    }


def test_summary_cross_checks_paired_bounds_against_six_policy_selection(sample, tmp_path):
    ranked, data = sample
    path = tmp_path / "x.json"
    path.write_text(json.dumps(data))
    view.attach([path], ranked)
    for (_, method, _, _), (_, r) in ranked.items():
        if method == "xmimic":
            dr = r["recipe_pair"]["consistency"]["dr"]["draws"]
            assert dr["cases"]["certain"] == dr["cases"]["possible"] == 750
            assert dr["controls"]["certain"] == 0 and dr["controls"]["possible"] == 2
            assert dr["remove"] == 54
            assert dr["bounds"] == pytest.approx([748 / 1075, 750 / 1075])
            assert dr["sensitivity"] == pytest.approx([(748 - 54) / 1021, 750 / 1021])
            assert "runtime" not in dr and "patterns" not in dr["cases"]
        else:
            assert "draws" not in r.get("recipe_pair", {}).get("consistency", {}).get("dr", {})
    with pytest.raises(ValueError, match="Duplicate"):
        view.attach([path], ranked)


@pytest.mark.parametrize(
    ("path", "bad"),
    [
        (("schema",), "wrong"),
        (("policies_sha256",), "f" * 64),
        (("method",), "partymimic"),
        (("runtime", "xml_sha256"), "0" * 64),
        (("runtime", "numpy"), "/tmp/private"),
        (("runtime", "implementation", "sim.py"), "unknown"),
        (("sample", "common"), 129456),
        (("sample", "steps", "median"), -1),
        (("sample", "height_mm", "p95"), 4),
        (("sample", "pairs"), 1074),
        (("sample", "ids"), [1]),
        (("cases", "certain"), 751),
        (("controls", "possible"), True),
        (("cases", "per_draw", 0, "Y"), 750),
        (("controls", "patterns", "XYZ"), 1),
        (("paired", 0, 2), 3),
        (("paired", 0, 0), False),
        (("failures", 1), [0] * 6),
        (("failures", 2), [3, 0, 0, 0, 0, 0]),
        (("repeat", "classifications", 1), [1, 1074, 0]),
        (("repeat", "failures"), [0, 1, 0, 0, 0, 0]),
        (("repeat", "max_abs_mm"), 5.0),
        (("repeat", "exact"), 12899),
        (("repeat", "p95_abs_mm"), -1),
    ],
)
def test_reject_mismatched_aggregate_or_replay_identity(sample, tmp_path, path, bad):
    ranked, data = sample
    obj = deepcopy(data)
    dest = obj
    for key in path[:-1]:
        dest = dest[key]
    dest[path[-1]] = bad
    file = tmp_path / "bad.json"
    file.write_text(json.dumps(obj))
    with pytest.raises(ValueError):
        view.attach([file], ranked)
