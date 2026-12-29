"""Changing conditions can hide motion failures behind equal totals."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from mimicplayground import conditions
from mimicplayground.compare import IDENTITY
from mimicplayground.sim import PROFILES


def sample():
    # Of the four motions, only 3 succeeds for both trackers under all three conditions.
    raw = {}
    paths = {}
    points = {}
    stamps = {}
    for name, failures in (("a", (0, 1, 0)), ("b", (2, 2, 2))):
        profiles = {p: {"failed": 1} for p in PROFILES}
        records = {
            i: {
                p: {"failed": i == f, "mpjpe_mm": 10 * i + j, "root_xy_cm": (10 * i + j) / 5}
                for j, (p, f) in enumerate(zip(PROFILES, failures, strict=True))
            }
            for i in (2, 0, 3, 1)
        }
        stamps[name] = {"policy_sha256": name * 64, "checkpoint_sha256": "c" * 64}
        paths[name] = name
        points[name] = {"failed": 1, "delay20_failed": 1, "dr_failed": 1}
        raw[name] = (
            dict.fromkeys(IDENTITY, "test")
            | {
                "scope": "test",
                "split": "full",
                "policy_sha256": name * 64,
                "count": 4,
                "profiles": profiles,
            },
            records,
        )
    manifest = dict.fromkeys(IDENTITY, "test") | {"runs": stamps, "scope": "test", "clips": 4}
    return raw, paths, manifest, points


def build(monkeypatch):
    raw, paths, manifest, points = sample()
    monkeypatch.setattr(conditions, "replay", raw.get)
    monkeypatch.setattr(conditions, "for_scope", lambda _: SimpleNamespace(clips=4, protocol="test"))
    return conditions.collect(paths, manifest, points), manifest, points


@pytest.fixture
def repeats(monkeypatch):
    raw, paths, manifest, points = sample()
    raw["c"] = deepcopy(raw["a"])
    raw["c"][0]["policy_sha256"] = "c" * 64
    manifest["runs"]["c"] = {"policy_sha256": "c" * 64, "checkpoint_sha256": "d" * 64}
    paths["c"] = "c"
    points["c"] = deepcopy(points["a"])
    # Seed order differs from both the policy names and the motion order on disk.
    for seed, name in enumerate(("b", "c", "a"), start=1):
        points[name].update(method="example", seed=seed)
        for i, record in raw[name][1].items():
            record["nominal"]["mpjpe_mm"] += seed * i
            record["dr"]["failed"] = True
        points[name]["dr_failed"] = 4
        raw[name][0]["profiles"]["dr"]["failed"] = 4
    monkeypatch.setattr(conditions, "replay", raw.get)
    monkeypatch.setattr(conditions, "for_scope", lambda _: SimpleNamespace(clips=4, protocol="test"))
    return paths, manifest, points


def test_seed_repeats_count_exact_patterns_and_motion_level_spread(repeats):
    paths, manifest, points = repeats
    data = conditions.collect(paths, manifest, points)
    assert data["common"] == 0
    study = data["repeatability"]["example"]
    assert study["runs"] == ["b", "c", "a"]
    nominal = study["profiles"]["nominal"]
    assert nominal["failure_patterns"] == [2, 1, 0, 0, 0, 0, 1, 0]
    # Motions 1 and 3 pass nominally in all seeds. Their MPJPE spans are 2 and 6 mm.
    assert nominal["median_span_mm"] == 4
    assert nominal["p95_span_mm"] == pytest.approx(5.8)
    assert study["profiles"]["dr"] == {
        "failure_patterns": [0] * 7 + [4],
        "median_span_mm": None,
        "p95_span_mm": None,
    }
    assert conditions.checked(data, manifest, points) == data


@pytest.mark.parametrize("seed", [0, 4])
def test_only_a_complete_formal_seed_set_has_repeats(repeats, seed):
    paths, manifest, points = repeats
    points["c"]["seed"] = seed
    data = conditions.collect(paths, manifest, points)
    assert "repeatability" not in data
    assert data["schema"] == conditions.SCHEMA


@pytest.mark.parametrize(
    "defect", ["seed", "order", "missing", "private", "sums", "boolean", "span", "empty"]
)
def test_repeatability_reconciles_with_each_seed(repeats, defect):
    paths, manifest, points = repeats
    data = conditions.collect(paths, manifest, points)
    study = data["repeatability"]["example"]
    nominal = study["profiles"]["nominal"]
    if defect == "seed":
        points["a"]["seed"] = 2
    elif defect == "order":
        study["runs"].reverse()
    elif defect == "missing":
        data["repeatability"].clear()
    elif defect == "private":
        nominal["ids"] = [0]
    elif defect == "sums":
        # Same total failures and number of motions, moved to a different seed.
        nominal["failure_patterns"] = [2, 1, 0, 1, 0, 0, 0, 0]
    elif defect == "boolean":
        nominal["failure_patterns"][1] = True
    elif defect == "span":
        nominal["p95_span_mm"] = 1.0
    else:
        study["profiles"]["dr"]["median_span_mm"] = 0
    with pytest.raises(ValueError):
        conditions.checked(data, manifest, points)


def test_transitions_pair_motion_ids_and_keep_the_joint_success_set(monkeypatch):
    result, manifest, points = build(monkeypatch)
    assert result["common"] == 1
    a = result["runs"]["a"]
    assert a["delay20"]["lost"] == a["delay20"]["recovered"] == 1
    assert a["dr"]["lost"] == a["dr"]["recovered"] == 0
    assert a["nominal"] == {"mpjpe_mm": 30, "root_xy_cm": 6}
    assert a["delay20"] == {
        "mpjpe_mm": 31,
        "root_xy_cm": 6.2,
        "lost": 1,
        "recovered": 1,
        "worse": 1,
        "p95_delta_mm": 1,
    }
    assert result["runs"]["b"]["dr"]["lost"] == 0
    assert conditions.checked(result, manifest, points) == result
    assert "id" not in a


@pytest.fixture
def earlier(monkeypatch):
    raw, _, manifest, points = sample()
    for r in points.values():
        r["seconds"] = 10.0
    early, rows = deepcopy(raw["b"])
    early["policy_sha256"] = "e" * 64
    for i, record in rows.items():
        record["nominal"]["failed"] = False
        record["nominal"]["mpjpe_mm"] += 5
        record["dr"]["failed"] = i != 0
    paths = {k: Path(k) / "private-last" / "final" for k in raw}
    originals = {paths[k]: v for k, v in raw.items()}
    originals[Path("a/private-early/final")] = (early, rows)
    monkeypatch.setattr(conditions, "replay", originals.__getitem__)
    monkeypatch.setattr(conditions, "for_scope", lambda _: SimpleNamespace(clips=4, protocol="test"))
    manifest["runs"]["a"]["earlier_frontier"] = [
        {"seconds": 7.5, "policy_sha256": "e" * 64, "checkpoint_sha256": "d" * 64}
    ]
    front = [points["b"] | {"run": "b"}]
    front.append(
        {
            "run": "a",
            "file": "private-early",
            "seconds": 7.5,
            "failed": 0,
            "delay20_failed": 1,
            "dr_failed": 3,
        }
    )
    return paths, manifest, points, front


def test_paired_earlier_save_comparison_keeps_same_run_and_profile(earlier):
    paths, manifest, points, front = earlier
    d = conditions.collect(paths, manifest, points, frontier=front)
    assert "private" not in str(d)
    assert d["common"] == 1
    (change,) = d["earlier"]
    assert change["run"] == "a" and change["seconds"] == 7.5
    nominal, delay, dr = [change["profiles"][k] for k in PROFILES]
    assert nominal["lost"] == 1 and nominal["recovered"] == 0 and nominal["common"] == 3
    assert nominal["mpjpe_mm"] == [25, 20]
    assert nominal["root_xy_cm"] == [4, 4]
    assert delay["lost"] == delay["recovered"] == 1 and delay["common"] == 2
    assert dr["lost"] == 1 and dr["recovered"] == 3 and dr["common"] == 0
    assert dr["mpjpe_mm"] == [None, None] and dr["root_xy_cm"] == [None, None]
    assert conditions.checked(d, manifest, points, frontier=front) == d
    for key, val in (("lost", 2), ("recovered", True), ("common", -1), ("mpjpe_mm", [1, None]), ("ids", [])):
        bad = deepcopy(d)
        bad["earlier"][0]["profiles"]["delay20"][key] = val
        with pytest.raises(ValueError):
            conditions.checked(bad, manifest, points, frontier=front)
    with pytest.raises(ValueError):
        conditions.checked(d, manifest, points, frontier=front[:-1])
    with pytest.raises(ValueError):
        conditions.checked(d, manifest, points, frontier=front + front)


@pytest.mark.parametrize("bad", ["timestamp", "policy", "profile"])
def test_earlier_replay_cannot_be_relabelled(earlier, bad):
    paths, manifest, points, front = earlier
    if bad == "profile":
        front[1]["dr_failed"] -= 1
    elif bad == "timestamp":
        front[1]["seconds"] += 0.01
    else:
        manifest["runs"]["a"]["earlier_frontier"][0]["policy_sha256"] = "3" * 64
    with pytest.raises(ValueError):
        conditions.collect(paths, manifest, points, frontier=front)


def test_all_failures_have_counts_but_no_comparable_error(monkeypatch):
    raw, paths, manifest, points = sample()
    raw["a"][1][0]["dr"]["failed"] = False
    raw["a"][1][3]["dr"]["failed"] = True
    monkeypatch.setattr(conditions, "replay", raw.get)
    monkeypatch.setattr(conditions, "for_scope", lambda _: SimpleNamespace(clips=4, protocol="test"))
    result = conditions.collect(paths, manifest, points)
    assert result["common"] == 0
    for r in result["runs"].values():
        assert r["nominal"]["mpjpe_mm"] is None
        assert r["dr"]["p95_delta_mm"] is None
        assert r["dr"]["worse"] is None
    assert result["runs"]["a"]["dr"]["lost"] == 1


@pytest.mark.parametrize(
    "case", ["count", "overlap", "missing", "extra", "nan", "identity", "negative", "worse"]
)
def test_reject_inconsistent_public_evidence(monkeypatch, case):
    result, manifest, points = build(monkeypatch)
    a = result["runs"]["a"]
    if case == "count":
        a["dr"]["lost"] = 1
    elif case == "overlap":
        result["common"] = 3
    elif case == "missing":
        result["runs"].pop("a")
    elif case == "extra":
        a["dr"]["ids"] = [123]
    elif case == "nan":
        a["nominal"]["mpjpe_mm"] = float("nan")
    elif case == "identity":
        manifest["runs"]["b"]["checkpoint_sha256"] = "f" * 64
    elif case == "negative":
        a["dr"]["lost"] = a["dr"]["recovered"] = -1
    elif case == "worse":
        a["delay20"]["worse"] = 2
    with pytest.raises(ValueError):
        conditions.checked(result, manifest, points)


@pytest.mark.parametrize(
    "case", ["policy", "split", "profile", "identity", "scope", "id", "count", "partial"]
)
def test_private_evidence_must_match_each_release(monkeypatch, case):
    raw, paths, manifest, points = sample()
    monkeypatch.setattr(conditions, "replay", raw.get)
    monkeypatch.setattr(conditions, "for_scope", lambda _: SimpleNamespace(clips=4, protocol="test"))
    meta, records = raw["b"]
    if case == "policy":
        meta["policy_sha256"] = "a" * 64
    elif case == "split":
        meta["split"] = "dev"
    elif case == "profile":
        meta["profiles"].pop("dr")
    elif case == "identity":
        meta["mujoco"] = "other"
    elif case == "scope":
        meta["scope"] = "subset"
    elif case == "id":
        records[4] = records.pop(1)
    elif case == "count":
        points["a"]["failed"] = 2
    elif case == "partial":
        paths.pop("b")
    with pytest.raises(ValueError):
        conditions.collect(paths, manifest, points)
