"""Connect the first certified pass to the final policy even without an earlier Pareto entry."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from mimicplayground import after_coverage, boards, conditions
from mimicplayground.compare import IDENTITY
from mimicplayground.data import sha
from mimicplayground.evaluate import save
from mimicplayground.nominations import selection_digest
from mimicplayground.sim import PROFILES


@pytest.fixture
def pair(tmp_path, monkeypatch):
    # The second policy loses motion 0. MPJPE changes by -10, 0 and +2 on motions 1–3.
    name = "xmimic-budget30-s1"
    root = tmp_path / "private"
    (root / "weights").mkdir(parents=True)
    raw, saves = {}, []
    identity = dict.fromkeys(IDENTITY, "test")
    info = identity | {"scope": "test", "budget_s": 1800}
    save(root / "run.json", info)
    for idx, policy in enumerate(("a", "b"), 1):
        file = f"ckpt_{idx:06d}.npz"
        weights = root / "weights" / file
        weights.write_text(policy)
        ck = {"file": file, "seconds": 20 * idx, "sha256": sha(weights)}
        saves.append(ck)
        stage = "nominal" if idx == 1 else "final"
        path = root / "eval" / file / stage
        path.mkdir(parents=True)
        order = (2, 3, 1, 0) if idx == 1 else (3, 2, 0, 1)
        values = [999, 20, 20, 20] if idx == 1 else [999, 10, 20, 22]
        profiles = ("nominal",) if stage == "nominal" else PROFILES
        rows = {
            i: {
                p: {
                    "failed": idx == 2 and i == 0,
                    "steps": 3 if idx == 2 and i == 0 else i + 10,
                    "progress": 0.3 if idx == 2 and i == 0 else 1,
                    "mpjpe_mm": values[i],
                    "root_xy_cm": values[i] / 10,
                }
                for p in profiles
            }
            for i in order
        }
        means = {"failed": int(idx == 2), "mpjpe_mm": sum(values) / 4, "root_xy_cm": sum(values) / 40}
        summary = identity | {
            "profiles": dict.fromkeys(profiles, means),
            "scope": "test",
            "count": 4,
            "policy_sha256": policy * 64,
            "split": "full",
            "ids_sha256": selection_digest(range(4)),
        }
        save(path / "summary.json", summary)
        raw[path] = summary, rows
    save(root / "checkpoints.json", saves)
    monkeypatch.setattr(conditions, "for_scope", lambda _: SimpleNamespace(clips=4, protocol="test"))
    monkeypatch.setattr(conditions, "replay", raw.__getitem__)
    monkeypatch.setattr(boards, "replay_evidence", lambda folder, stage, ck, info: raw[folder / stage])
    manifest = identity | {
        "scope": "test",
        "runs": {name: {"policy_sha256": "b" * 64, "checkpoint_sha256": saves[1]["sha256"]}},
        "clips": 4,
    }
    fixed = {name: {"seconds": 40, "failed": 1, "dr_failed": 1, "delay20_failed": 1}}
    speeds = {name: {"time_to_coverage_s": 20}}
    return SimpleNamespace(
        root=root, name=name, raw=raw, paths={name: path}, speeds=speeds, fixed=fixed, manifest=manifest
    )


def build(pair):
    first = after_coverage.prepare(pair.paths, pair.manifest, pair.fixed, pair.speeds)
    after_coverage.verify(pair.manifest, pair.fixed, pair.speeds)
    return conditions.collect(pair.paths, pair.manifest, pair.fixed, first_passes=first)


def test_motion_changes_align_ids_and_exclude_a_later_failure(pair):
    data = build(pair)
    proof = pair.manifest["first_passes"][pair.name]
    assert proof["stage"] == "nominal" and proof["seconds"] == 20
    assert proof["policy_sha256"] == "a" * 64
    change = data["after_coverage"][pair.name]
    assert change["common"] == 3 and change["lost"] == 1 and change["recovered"] == 0
    assert change["mpjpe_mm"] == pytest.approx([20, 52 / 3])
    assert change["root_xy_cm"] == pytest.approx([2, 5.2 / 3])
    assert change["better"] == change["worse"] == 1
    assert change["median_delta_mm"] == 0
    assert change["p95_delta_mm"] == pytest.approx(1.8)
    assert not any(s in str(data) for s in ("private", ".npz", "policy_sha256", "ids_sha256"))


@pytest.mark.parametrize("first", [None, 40])
def test_unresolved_or_last_save_has_no_followup(pair, first):
    pair.speeds[pair.name]["time_to_coverage_s"] = first
    data = build(pair)
    assert "after_coverage" not in data and "first_passes" not in pair.manifest


@pytest.mark.parametrize(
    "which", ["early", "last", "duration", "count", "steps", "identity", "fail", "time", "weights"]
)
def test_refuse_inconsistent_private_replays(pair, which):
    (early, before), (last, after) = pair.raw.values()
    if which in ("early", "last"):
        (early if which == "early" else last)["ids_sha256"] = selection_digest([2, 3, 1, 0])
    elif which == "duration":
        after[2]["nominal"]["steps"] += 1
    elif which == "count":
        before.pop(2)
    elif which == "steps":
        after[0]["nominal"]["progress"] = 0.4
    elif which == "identity":
        early["xml_sha256"] = "other"
    elif which == "fail":
        early["profiles"]["nominal"]["failed"] = 1
    elif which == "time":
        pair.speeds[pair.name]["time_to_coverage_s"] += 1
    else:
        (pair.root / "weights/ckpt_000001.npz").write_text("changed")
    with pytest.raises(ValueError):
        build(pair)


@pytest.mark.parametrize("which", ["missing", "more", "early", "hash", "stage", "frontier"])
def test_only_the_same_speedrun_certificate_can_supply_the_first_policy(pair, which):
    build(pair)
    meta = pair.manifest["first_passes"][pair.name]
    if which == "missing":
        pair.manifest["first_passes"].clear()
    elif which == "more":
        pair.manifest["first_passes"]["secret"] = meta
    elif which == "early":
        pair.speeds[pair.name]["time_to_coverage_s"] = 10
    elif which == "hash":
        meta["checkpoint_sha256"] = "wrong"
    elif which == "stage":
        meta["stage"] = "dev"
    else:
        pair.manifest["runs"][pair.name]["earlier_frontier"] = [
            meta | {"stage": "final", "policy_sha256": "f" * 64}
        ]
    with pytest.raises(ValueError):
        after_coverage.verify(pair.manifest, pair.fixed, pair.speeds)


@pytest.mark.parametrize(
    "field,value",
    [
        ("common", 4),
        ("lost", 0),
        ("better", 3),
        ("worse", True),
        ("median_delta_mm", 2.1),
        ("p95_delta_mm", float("nan")),
        ("mpjpe_mm", [None, 15]),
        ("ids", [1, 2, 3]),
    ],
)
def test_verify_distribution_and_totals_when_reloading_aggregates(pair, field, value):
    data = deepcopy(build(pair))
    data["after_coverage"][pair.name][field] = value
    with pytest.raises(ValueError):
        conditions.checked(data, pair.manifest, pair.fixed)


def test_cannot_drop_the_paired_metrics_while_retaining_a_first_pass_stamp(pair):
    data = build(pair)
    del data["after_coverage"]
    with pytest.raises(ValueError):
        conditions.checked(data, pair.manifest, pair.fixed)
