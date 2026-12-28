"""Changing conditions can hide motion failures behind equal totals."""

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
