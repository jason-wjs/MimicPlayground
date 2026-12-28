"""A witnessed failure rules out a coverage claim. Passing this subset cannot certify one."""

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from mimicplayground import boards, replay_queue, score
from mimicplayground.data import sha


def source(tmp_path, monkeypatch, split="dev"):
    xml = tmp_path / "robot.xml"
    xml.write_text("xml")
    profiles = score.STAGES[split][1]
    base = {
        "scope": "subset",
        "protocol": "boneseed-g1-h100-v1",
        "states": "abc",
        "revision": "x",
        "init": "p_init",
        "fixture_sha256": "y",
        "ids_sha256": "z",
        "split": split,
    }
    bounds = [(i, 12 * i, 12 * i + 8, np.array([i])) for i in [50, 21, 163, 2, 5]]
    d = base | {"xml_sha256": sha(xml), "policy_sha256": "a" * 64, "profiles": dict.fromkeys(profiles)}
    rows = {
        i: {p: {"failed": i in (2, 21) if p == "nominal" else True} for p in profiles} for i, *_ in bounds
    }
    monkeypatch.setattr(score, "replay", lambda _: (d, rows))

    def select(store, name, raw):
        assert store == tmp_path and not raw and name == split
        return base.copy(), list(bounds)

    return xml, d, rows, select


@pytest.mark.parametrize("split", ["quick", "dev", "screen"])
def test_witness_uses_only_well_formed_nominal_failures_preserving_global_ids(tmp_path, monkeypatch, split):
    xml, d, _, select = source(tmp_path, monkeypatch, split)
    data, bounds = score.witness_selection(tmp_path, tmp_path, xml, select)
    assert [b[0] for b in bounds] == [2, 21]
    assert [b[3][0] for b in bounds] == [2, 21]
    assert data["witness_split"] == split
    assert data["scope"] == "subset" and data["split"] == "witness"
    assert data["ids_sha256"] == hashlib.sha256(np.array([2, 21], "<i8").tobytes()).hexdigest()
    assert data["baseline_sha256"] == d["policy_sha256"]


@pytest.mark.parametrize(
    "change", ["scope", "ids", "xml", "fixture", "split", "raw", "success", "profile", "empty"]
)
def test_invalid_nominations_are_rejected(tmp_path, monkeypatch, change):
    xml, d, rows, select = source(tmp_path, monkeypatch)
    if change == "ids":
        rows[500] = rows.pop(50)
    if change == "xml":
        xml.write_text("changed")
    if change == "scope":
        d["scope"] = "bones129k"
    if change == "raw":
        d["init"] = "raw"
    if change == "fixture":
        d["fixture_sha256"] = "wrong"
    if change == "split":
        d["split"] = "tail"
    if change == "success":
        for p in rows.values():
            p["nominal"]["failed"] = False
    if change == "profile":
        del d["profiles"]["nominal"]
    if change == "empty":
        rows.clear()
    with pytest.raises(ValueError):
        score.witness_selection(tmp_path, tmp_path, xml, select)


def test_witnesses_only_remove_earlier_impossible_saves():
    rows = [{"seconds": 2, "full": False, "failed": 1}, {"seconds": 4, "full": True, "failed": 0}]
    assert boards.milestone(rows, 0)["seconds"] == 4
    assert boards.milestone(rows, 1)["status"] == "unresolved"
    assert boards.milestone(rows[:1], 0)["status"] == "not_reached"
    assert boards.milestone(rows[:1], 1)["seconds"] is None


def test_witness_needs_a_source_before_submission():
    args = SimpleNamespace(stage="witness", batch=96, reuse_nominal=False, failures_from=None)
    with pytest.raises(ValueError, match="baseline"):
        replay_queue.add(args)


@pytest.mark.parametrize("change", ["valid", "selection", "source", "full", "missing"])
def test_board_checks_witness_scope_and_clip_digest(tmp_path, monkeypatch, change):
    xml, base, _, select = source(tmp_path, monkeypatch)
    data, bounds = score.witness_selection(tmp_path, tmp_path, xml, select)
    d = data | {"count": len(bounds), "policy_sha256": sha(xml), "profiles": {"nominal": {"failed": 1}}}
    clips = {b[0]: {} for b in bounds}
    monkeypatch.setattr(boards, "replay", lambda _: (d, clips))
    monkeypatch.setattr(boards, "verified_policy", lambda *_: xml)
    info = base | {"scope": "bones129k"}
    if change == "valid":
        assert boards.evidence(tmp_path, "witness", {}, info) == d
        return
    if change == "selection":
        d["ids_sha256"] = "x"
    if change == "source":
        d["witness_split"] = "tail"
    if change == "full":
        d["scope"] = "bones129k"
    if change == "missing":
        del d["witness_split"]
    with pytest.raises(ValueError):
        boards.evidence(tmp_path, "witness", {}, info)
