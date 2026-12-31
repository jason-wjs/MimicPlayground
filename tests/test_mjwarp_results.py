"""Check public replay comparisons without private motion data or GPU dependencies."""

import json
from csv import DictReader
from itertools import product
from pathlib import Path

import pytest

from mimicplayground.catalog import BONES, FULL
from mimicplayground.sim import PROFILES

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"
WARP = ROOT / "mjwarp_g1"
FLASH = ROOT / "flashmimic_g1_v1"


def rows(path):
    with path.open() as stream:
        return list(DictReader(stream))


@pytest.mark.parametrize(
    "library,recipe,table,methods",
    [("bones", "budget30", "budget30.csv", 5), ("full323k", "official", "full_official.csv", 3)],
)
def test_scores_use_both_sides_of_each_primary_replay(library, recipe, table, methods):
    scores = rows(WARP / table)
    index = {(r["policy_sha256"], r["profile"], r["backend"]): r for r in scores}
    assert len(scores) == len(index) == methods * 3 * len(PROFILES) * 2
    assert len({(r["common_success"], r["common_steps"], r["common_contact"]) for r in scores}) == 1
    for r in rows(WARP / "parity.csv"):
        if r["library"] != library:
            continue
        n = {"bones": BONES, "full323k": FULL}[library].clips
        common = int(r["common_success"])
        assert n == int(r["motions"]) == common + int(r["cpu_failed"]) + int(r["lost"])
        assert n == common + int(r["gpu_failed"]) + int(r["recovered"])
        assert 0 <= int(r["different_failure_step"]) <= n - common - int(r["lost"]) - int(r["recovered"])
        if r["recipe"] != recipe or r["sample"] != "primary":
            continue
        for engine, backend in (("cpu", "cpu-v1"), ("gpu", "mjwarp-ordered")):
            score = index.pop((r["policy_sha256"], r["profile"], backend))
            assert (score["method"], score["seed"]) == (r["method"], r["seed"])
            assert score["summary_sha256"] == r[f"{engine}_summary_sha256"]
            assert score["failed"] == r[f"{engine}_failed"]
            assert int(score["common_success"]) <= common
    assert not index


def test_flashmimic_first_pass_and_fixed_budgets_share_each_seed_ledger():
    replays = rows(FLASH / "full.csv")
    ledgers = {r["seed"]: r for r in rows(FLASH / "witnesses.csv") if r["seed"] != "0"}
    curve = {r["policy_sha256"]: r for r in rows(WARP / "curve.csv")}
    expected = set(product(("1", "2", "3"), ("first", "1200", "1500", "1800")))
    for key in ("policy_sha256", "cpu_summary_sha256", "gpu_summary_sha256"):
        assert len({r[key] for r in replays}) == len(expected)
    for r in replays:
        first = r["first_99"] == "1"
        expected.remove((r["seed"], "first" if first else r["mark_s"]))
        witness = ledgers[r["seed"]]
        assert r["ledger_sha256"] == witness["checkpoints_sha256"]
        assert int(r["mark_s"]) - 30 < float(r["save_s"]) <= int(r["mark_s"])
        if first:
            assert int(witness["saves_by_990s"]) <= int(r["earlier_saves"]) < int(witness["saves"])
            assert int(witness["min_witnessed_failures"]) > BONES.milestones["99.9"]
            assert int(r["cpu_failed"]) <= BONES.milestones["99"] < int(r["min_earlier_failures"])
        else:
            point = curve[r["policy_sha256"]]
            assert (r["seed"], r["mark_s"], r["save_s"]) == (
                point["seed"],
                point["budget_s"],
                point["save_s"],
            )
            assert r["gpu_summary_sha256"] == point["gpu_summary_sha256"]
            assert r["gpu_failed"] == point["failed"]
        assert len(bytes.fromhex(r["gpu_summary_sha256"])) == 32
        both = int(r["cpu_failed"]) - int(r["cpu_only_failed"])
        assert both == int(r["gpu_failed"]) - int(r["gpu_only_failed"])
        assert 0 <= int(r["different_failure_step"]) <= both
    assert not expected


def test_delay_comparison_uses_the_same_full_policies_on_both_backends():
    scores = [r for r in rows(FLASH / "delay.csv") if r["split"] == "bones" and r["seed"] != "0"]
    cpu = {(r["policy_sha256"], r["profile"]): r for r in scores if r["replay"] == "cpu"}
    assert len(scores) == 2 * len(cpu) == 2 * 2 * 3 * len(PROFILES)
    assert len({(r["common"], r["steps_common"], r["common_contact"]) for r in scores}) == 1
    for gpu in scores:
        if gpu["replay"] == "cpu":
            continue
        ref = cpu.pop((gpu["policy_sha256"], gpu["profile"]))
        assert (ref["seed"], ref["recipe"], ref["save_s"]) == (gpu["seed"], gpu["recipe"], gpu["save_s"])
        both = int(ref["failed"]) - int(gpu["cpu_only_failed"])
        assert both == int(gpu["failed"]) - int(gpu["gpu_only_failed"])
        assert 0 <= int(gpu["different_failure_step"]) <= both
    assert not cpu


def test_gpu_nominations_are_only_a_subset_of_the_cpu_evidence():
    primary = {
        (r["policy_sha256"], r["profile"]): r
        for r in rows(WARP / "parity.csv")
        if r["sample"] == "primary" and r["library"] == "bones" and r["method"] == "partymimic"
    }
    candidates = {}
    for r in rows(WARP / "witness.csv"):
        policy = r["policy_sha256"]
        ref = primary.pop((policy, r["profile"]))
        assert r["cpu_full_failed"] == ref["cpu_failed"] and r["gpu_failed"] == ref["gpu_failed"]
        group = r["candidates"], r["nomination_sha256"], r["fresh_summary_sha256"]
        assert candidates.setdefault(policy, group) == group
        assert int(r["gpu_failed"]) <= int(r["candidates"]) <= 384
        assert int(r["fresh_failed_matching"]) <= min(int(r["fresh_failed"]), int(r["gpu_failed"]))
        archive = int(r["full_failed_on_candidates"])
        assert int(ref["cpu_failed"]) - int(ref["recovered"]) <= archive <= int(ref["cpu_failed"])
        assert archive - int(r["recoveries"]) + int(r["new_failures"]) == int(r["fresh_failed"])
    assert not primary and len(candidates) == 6


def test_each_first_pass_includes_every_previous_save():
    traces = json.loads((ROOT / "g1_dev_v1/bones129k.json").read_text())["runs"]
    prefix = rows(WARP / "first.csv")
    saves = {(r["method"], int(r["seed"]), int(r["save"])): r for r in prefix}
    assert len(saves) == len(prefix) == len({r["policy_sha256"] for r in prefix})
    paired = {r["policy_sha256"]: r for r in rows(WARP / "parity.csv") if r["sample"] == "first_pass"}
    assert len(paired) == 6
    for run in traces:
        trace = run["nominal_trace"]
        if run["recipe"] != "budget30" or not run["seed"]:
            continue
        if not any(t["full_nominal"] and t["failure_floor"] == 0 for t in trace):
            continue
        for i, point in enumerate(trace, 1):
            save = saves.pop((run["method"], run["seed"], i))
            assert abs(float(save["save_s"]) - point["seconds"]) < 1e-8
            assert int(save["cpu_full"]) == point["full_nominal"]
            assert int(save["cpu_failed_at_least"]) == point["failure_floor"]
            assert (int(save["gpu_failed"]) == 0) == (point["failure_floor"] == 0)
            if point["full_nominal"] and not point["failure_floor"]:
                pair = paired.pop(save["policy_sha256"])
                assert pair["cpu_failed"] == "0"
                assert pair["gpu_summary_sha256"] == save["gpu_summary_sha256"]
                assert pair["gpu_failed"] == save["gpu_failed"]
                break
    assert not saves and not paired


def test_each_full_recipe_pair_uses_the_official_replay():
    scores = rows(WARP / "full.csv")
    runs = json.loads((ROOT / "g1_dev_v1/full323k.json").read_text())["runs"]
    selected = {(r["method"], str(r["seed"]), r["recipe"]): r for r in runs if r["seed"]}
    for row in scores:
        run = selected[row["method"], row["seed"], row["recipe"]]
        assert row["policy_sha256"] == run["policy_sha256"]
        assert float(row["save_s"]) == pytest.approx(run["checkpoint_s"], abs=1e-8)
    by_key = {(r["method"], r["seed"], r["profile"], r["recipe"]): r for r in scores}
    assert len(scores) == len(by_key) == 3 * 3 * 2 * len(PROFILES)
    assert len({(r["common"], r["common_steps"], r["common_contact"]) for r in scores}) == 1
    for r in rows(WARP / "parity.csv"):
        if r["library"] != "full323k" or r["sample"] != "primary":
            continue
        key = r["method"], r["seed"], r["profile"]
        a = by_key.pop((*key, "official"))
        b = by_key.pop((*key, "budget30"))
        assert a["gpu_summary_sha256"] == r["gpu_summary_sha256"]
        assert a["policy_sha256"] == r["policy_sha256"] != b["policy_sha256"]
        assert a["failed"] == r["gpu_failed"]
        lost = int(b["lost_vs_official"])
        assert int(a["failed"]) + lost == int(b["failed"]) + int(b["recovered_vs_official"])
        assert int(a["common"]) <= FULL.clips - int(a["failed"]) - lost
    assert not by_key


def test_each_mode_comparison_links_to_the_same_cpu_replay():
    table = rows(WARP / "parity.csv")
    repeated = [r for r in table if r["sample"] == "repeat"]
    pairs = {
        frozenset((a["gpu_summary_sha256"], b["gpu_summary_sha256"]))
        for i, a in enumerate(repeated)
        for b in repeated[:i]
        if (a["policy_sha256"], a["profile"]) == (b["policy_sha256"], b["profile"])
    }
    primary = {
        (r["policy_sha256"], r["profile"]): r
        for r in table
        if r["sample"] == "primary" and r["library"] == "bones"
    }
    policies = {k for k, r in primary.items() if r["recipe"] == "budget30" and k[1] == "nominal"}
    modes = (("ordered", "ordered"), ("ordered", "strict"), ("strict", "strict"))
    expected = set(product(policies, modes))
    for r in rows(WARP / "modes.csv"):
        key = r["policy_sha256"], r["profile"]
        ref = primary[key]
        assert (r["method"], r["seed"], r["recipe"]) == (ref["method"], ref["seed"], ref["recipe"])
        assert r["cpu_summary_sha256"] == ref["cpu_summary_sha256"]
        assert r["cpu_failed"] == ref["cpu_failed"]
        assert r["a_summary_sha256"] != r["b_summary_sha256"]
        missed = BONES.clips - int(r["common_success"])
        assert missed == int(r["a_failed"]) + int(r["b_lost_vs_a"])
        assert missed == int(r["b_failed"]) + int(r["b_recovered_vs_a"])
        if r["same_clip_bytes"] == "true":
            assert int(r["identical"]) == BONES.clips and int(r["different_failure_step"]) == 0
            assert int(r["b_lost_vs_a"]) == int(r["b_recovered_vs_a"]) == 0
        if r["batch"] == "2048":
            expected.remove((key, (r["mode_a"], r["mode_b"])))
        else:
            assert r["batch"] == "4096" and r["mode_a"] == r["mode_b"] == "ordered"
            pairs.remove(frozenset((r["a_summary_sha256"], r["b_summary_sha256"])))
    assert not pairs and not expected
