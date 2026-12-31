"""Check public replay comparisons without private motion data or GPU dependencies."""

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
