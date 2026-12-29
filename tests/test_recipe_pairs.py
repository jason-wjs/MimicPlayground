"""Match independently trained official and Budget30 policies on a full library."""

import json
from copy import deepcopy

import pytest

from mimicplayground import conditions, recipe_pairs
from mimicplayground.compare import IDENTITY
from mimicplayground.nominations import selection_digest
from mimicplayground.sim import PROFILES


@pytest.fixture
def evidence(monkeypatch):
    ranked, raw = {}, {}
    # Nominal passes change on two clips, delay has no shared success, DR has four.
    for j, recipe in enumerate(("official", "budget30")):
        run = "m-" + recipe + "-s1"
        source = {
            "upstream": "e" * 40,
            "adapter_sha256": "f" * 64,
            "party_loader_sha256": None,
            "policy_sha256": "ab"[j] * 64,
            "checkpoint_sha256": "cd"[j] * 64,
        }
        manifest = dict.fromkeys(IDENTITY, "test") | {
            "scope": "test",
            "clips": 4,
            "recipe": recipe,
            "runs": {run: source},
            "index_sha256": "1" * 64,
            "ordered_names_sha256": "2" * 64,
            "rules_sha256": "3" * 64,
            "budget_s": 1800,
            "frames": 100,
            "gpu": "H100",
            "memory_mib": 81559,
            "driver": "driver",
        }
        point = {
            "run": run,
            "recipe": recipe,
            "method": "m",
            "seed": 1,
            "seconds": 100 + 1500 * j,
            "count": 4,
            "failed": 1,
            "delay20_failed": 2,
            "dr_failed": 0,
        }
        ranked["test", "m", recipe, 1] = manifest, point
        ids = (3, 2, 1, 0) if j else (0, 1, 2, 3)
        rows = {
            i: {
                p: {"mpjpe_mm": 10 * i + (0, -2, 1, -1)[i] * j, "root_xy_cm": i + j, "failed": failed}
                for p, failed in zip(PROFILES, (i == j, i // 2 == j, False), strict=True)
            }
            for i in ids
        }
        summary = dict.fromkeys(IDENTITY, "test") | {
            "scope": "test",
            "count": 4,
            "split": "full",
            "profiles": dict.fromkeys(PROFILES),
            "policy_sha256": source["policy_sha256"],
            "ids_sha256": selection_digest(range(4)),
        }
        raw[recipe] = summary, rows
    monkeypatch.setattr(conditions, "replay", raw.__getitem__)
    return ranked, raw


def collect(ranked):
    return recipe_pairs.collect(ranked, "test", "m", 1, ["official", "budget30"])


@pytest.fixture
def three_seeds(evidence):
    from mimicplayground import recipe_consistency as study

    ranked, raw = evidence
    groups = []
    for recipe in recipe_pairs.RECIPES:
        key = "test", "m", recipe
        for seed in (2, 3):
            manifest, row = deepcopy(ranked[*key, 1])
            row["seed"] = seed
            ranked[*key, seed] = manifest, row
            raw[recipe + str(seed)] = deepcopy(raw[recipe])
        profiles = {
            name: {"failure_patterns": [4 - count, 0, 0, 0, 0, 0, 0, count]}
            for name, count in zip(PROFILES, (1, 2, 0), strict=True)
        }
        groups.append(
            {
                "scope": "test",
                "recipe": recipe,
                "cohort": "comparison",
                "conditions": {"repeatability": {"m": {"profiles": profiles}}},
            }
        )
    raw["budget302"][1][1]["dr"]["mpjpe_mm"] = 11.0
    raw["budget302"][1][2]["dr"]["mpjpe_mm"] = 18.0
    raw["budget302"][1][3]["dr"]["mpjpe_mm"] = 22.0
    paths = []
    for seed in (1, 2, 3):
        pair = [recipe + (str(seed) if seed != 1 else "") for recipe in recipe_pairs.RECIPES]
        paths.extend(pair)
        data = recipe_pairs.collect(ranked, "test", "m", seed, pair)
        for recipe in recipe_pairs.RECIPES:
            ranked["test", "m", recipe, seed][1]["recipe_pair"] = {"profiles": data["profiles"]}
    return ranked, groups, study.collect(ranked, groups, "test", "m", paths)


def test_grouped_consistency_cross_checks_condition_denominators(three_seeds, tmp_path, monkeypatch):
    import numpy as np

    from mimicplayground import recipe_consistency as study
    from mimicplayground import recipe_strata

    ranked, groups, doc = three_seeds
    monkeypatch.setattr(recipe_strata, "groups", lambda store, manifest: np.asarray([0, 0, 15, 15]))
    paths = [recipe + suffix for suffix in ("", "2", "3") for recipe in recipe_pairs.RECIPES]
    result = study.collect(ranked, groups, "test", "m", paths, store=tmp_path)
    assert result["policies_sha256"] == doc["policies_sha256"]
    cells = result["profiles"]["dr"]["duration_height"]
    assert cells["under5"]["low"] == [2, 2, 0, 0]
    assert result["profiles"]["nominal"]["duration_height"]["under5"]["low"] == [2, 0, 0, 0]
    path = tmp_path / "strata.json"
    path.write_text(json.dumps(result))
    study.attach([path], deepcopy(ranked), groups)
    cells["under5"]["middle"], cells["under5"]["low"] = cells["under5"]["low"], cells["under5"]["middle"]
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="group"):
        study.attach([path], ranked, groups)
    del result["profiles"]["dr"]["duration_height"]
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="group"):
        study.attach([path], ranked, groups)


def test_six_replays_distinguish_repeatable_losses_and_reversals_by_motion(three_seeds, tmp_path):
    from mimicplayground import recipe_consistency as study

    ranked, groups, doc = three_seeds
    assert {p: item["patterns"] for p, item in doc["profiles"].items()} == {
        "nominal": {"RRR": 1, "LLL": 1, "WWW": 1, "BBB": 1},
        "delay20": {"RRR": 2, "LLL": 2},
        "dr": {"TTT": 1, "BWB": 1, "WBW": 1, "BBB": 1},
    }
    # One seed improves by 8 mm but the other two improve by exactly 1 mm.
    assert doc["profiles"]["dr"]["minimum_mm"] == {"1": [1, 0], "2": [0, 0], "5": [0, 0]}
    assert doc["profiles"]["nominal"]["minimum_mm"]["1"] == [1, 1]
    assert doc["profiles"]["delay20"]["minimum_mm"]["1"] == [0, 0]
    path = tmp_path / "six.json"
    path.write_text(json.dumps(doc))
    study.attach([path], ranked, groups)
    for _, row in ranked.values():
        view = row["recipe_pair"]["consistency"]
        assert view["dr"]["common"] == 4 and view["dr"]["mixed"] == 2
        assert view["dr"]["better_all"] == view["nominal"]["worse_all"] == 1
        assert view["delay20"]["common"] == 0
        assert view["delay20"]["lost_all"] == view["delay20"]["recovered_all"] == 2
        assert "sha256" not in str(view)
    with pytest.raises(ValueError, match="Duplicate"):
        study.attach([path], ranked, groups)


@pytest.mark.parametrize(
    "issue",
    [
        "count",
        "private",
        "type",
        "sign",
        "mask",
        "policy",
        "pair",
        "setup",
        "limit",
        "order",
        "float",
        "missing",
    ],
)
def test_consistency_requires_matching_seed_margins_and_failure_sets(three_seeds, issue, tmp_path):
    from mimicplayground import recipe_consistency as study

    ranked, groups, doc = three_seeds
    bins = doc["profiles"]["dr"]["patterns"]
    thresholds = doc["profiles"]["dr"]["minimum_mm"]
    manifest, row = ranked["test", "m", "official", 2]
    if issue == "count":
        bins["TTT"] += 1
    elif issue == "private":
        bins["path"] = bins.pop("BBB")
    elif issue == "type":
        bins["TTT"] = True
    elif issue == "sign":
        bins["BWW"] = bins.pop("BWB")
    elif issue == "mask":
        # Every per-seed total still agrees. Which motions failed across seeds changed.
        doc["profiles"]["delay20"]["patterns"] = {"RLR": 2, "LRL": 2}
    elif issue == "limit":
        thresholds["1"] = [1, 1]
    elif issue == "order":
        thresholds["5"] = [1, 0]
    elif issue == "float":
        thresholds["1"][0] = 1.0
    elif issue == "missing":
        del thresholds["2"]
    elif issue == "policy":
        manifest["runs"][row["run"]]["checkpoint_sha256"] = "0" * 64
    elif issue == "pair":
        del row["recipe_pair"]
    elif issue == "setup":
        manifest["driver"] = "other"
    path = tmp_path / "six.json"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        study.attach([path], ranked, groups)


def test_pair_only_completes_the_intersection_and_uses_id_order(evidence, tmp_path):
    ranked, _ = evidence
    d = collect(ranked)
    n, delay, dr = [d["profiles"][k] for k in PROFILES]
    assert n["lost"] == n["recovered"] == 1
    assert n["common"] == 2 and n["mpjpe_mm"] == [25, 25]
    assert n["root_xy_cm"] == [2.5, 3.5]
    assert n["better"] == n["worse"] == 1
    assert n["median_delta_mm"] == 0 and n["p95_delta_mm"] == pytest.approx(0.9)
    assert delay["common"] == 0 and delay["mpjpe_mm"] == [None, None]
    assert delay["median_delta_mm"] is None and delay["better"] == delay["worse"] == 0
    assert dr["common"] == 4 and dr["better"] == 2 and dr["worse"] == 1
    path = tmp_path / "pair.json"
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="Duplicate"):
        recipe_pairs.attach([path, path], deepcopy(ranked))
    recipe_pairs.attach([path], ranked)
    for _, row in ranked.values():
        assert row["recipe_pair"]["profiles"] == d["profiles"]
        assert "sha256" not in str(row["recipe_pair"])


@pytest.mark.parametrize("field", ["policy_sha256", "ids_sha256", "xml_sha256", "split"])
def test_rejects_replay_substitution(evidence, field):
    ranked, raw = evidence
    raw["budget30"][0][field] = "x"
    with pytest.raises(ValueError):
        collect(ranked)


@pytest.mark.parametrize("key", ["adapter_sha256", "upstream", "party_loader_sha256", "checkpoint_sha256"])
def test_pair_depends_on_implementation_and_both_weights(evidence, key):
    ranked, _ = evidence
    pair = collect(ranked)
    manifest, point = ranked["test", "m", "official", 1]
    manifest["runs"]["unrelated"] = {}
    assert recipe_pairs.checked(pair, ranked)
    manifest["runs"][point["run"]][key] = "a" * 64
    with pytest.raises(ValueError):
        recipe_pairs.checked(pair, ranked)


@pytest.mark.parametrize(
    "field,category",
    [
        ("nabla_train_sha256", "training implementation"),
        ("adapter_sha256", "training implementation"),
        ("nabla_cache_sha256", "training implementation"),
        ("driver", "hardware or driver"),
        ("xml_sha256", "library or evaluation protocol"),
    ],
)
def test_incompatible_recipes_explain_the_missing_pair_without_disclosing_hashes(evidence, field, category):
    ranked, _ = evidence
    manifest, point = ranked["test", "m", "official", 1]
    owner = manifest if field in recipe_pairs.ENVIRONMENT else manifest["runs"][point["run"]]
    owner[field] = "7" * 64
    recipe_pairs.attach([], ranked)
    for _, row in ranked.values():
        assert row["recipe_mismatch"] == [category]
        assert "recipe_pair" not in row
    with pytest.raises(ValueError, match=field):
        collect(ranked)


def test_absent_or_unpublished_pair_does_not_imply_incompatibility(evidence):
    ranked, _ = evidence
    recipe_pairs.attach([], ranked)
    assert not any("recipe_mismatch" in row for _, row in ranked.values())
    # Legacy summaries without provenance can still be viewed separately.
    ranked["test", "m", "official", 1][0].pop("driver")
    recipe_pairs.attach([], ranked)
    assert not any("recipe_mismatch" in row for _, row in ranked.values())
    with pytest.raises(ValueError, match="Incomplete"):
        collect(ranked)
    ranked.pop(("test", "m", "budget30", 1))
    recipe_pairs.attach([], ranked)
    assert not any("recipe_mismatch" in row for _, row in ranked.values())


@pytest.mark.parametrize(
    "key,value",
    [
        ("common", 3),
        ("lost", 0),
        ("better", True),
        ("worse", 2),
        ("p95_delta_mm", -1),
        ("median_delta_mm", float("nan")),
        ("clip_ids", []),
    ],
)
def test_pair_rejects_contradictions_and_clip_records(evidence, key, value):
    ranked, _ = evidence
    pair = collect(ranked)
    pair["profiles"]["nominal"][key] = value
    with pytest.raises(ValueError):
        recipe_pairs.checked(pair, ranked)
