"""The development report must use the same policies as the existing BONES studies."""

import csv
from copy import deepcopy
from pathlib import Path
from statistics import median
from xml.etree import ElementTree as xml

import pytest

from tools import terrain_study

ROOT = Path("benchmarks")


def published():
    def rows(name):
        with (ROOT / name).open() as file:
            return list(csv.DictReader(file))

    final = {
        (r["method"], r["seed"]): r
        for r in rows("flashmimic_g1_v1/cpu_budget30.csv")
        if r["profile"] == "nominal"
    }
    receipts = {
        (r["method"], r["seed"]): r["summary_sha256"]
        for r in rows("mjwarp_g1/budget30.csv")
        if r["profile"] == "nominal" and r["backend"] == "cpu-v1"
    }
    ledgers = {
        r["seed"]: r["checkpoints_sha256"]
        for r in rows("flashmimic_g1_v1/witnesses.csv")
        if r["method"] == "flashmimic-sprint-88"
    }
    panels = {str(t): {"policies": []} for t in (600, 1200, 1800)}
    for r in rows("mjwarp_g1/curve.csv"):
        if r["budget_s"] not in panels:
            continue
        key = r["method"], r["seed"]
        panels[r["budget_s"]]["policies"].append(
            {
                "method": key[0],
                "seed": int(key[1]),
                "seconds": float(r["save_s"]),
                "policy_sha256": r["policy_sha256"],
                "final_policy_sha256": final[key]["policy_sha256"],
                "checkpoint_sha256": final[key]["checkpoint_sha256"] if r["budget_s"] == "1800" else None,
                "flat_summary_sha256": receipts[key],
                "ledger_sha256": ledgers[key[1]] if key[0] == "flashmimic-sprint-88" else None,
            }
        )
    return panels


def test_all_three_cutoffs_match_policy_and_time_and_fifteen_final_cpu_receipts():
    panels = published()
    times = terrain_study.match(ROOT, panels)
    assert median(times["xmimic"]) == pytest.approx(87.696411)
    assert median(times["mimicnow"]) == pytest.approx(750.841575)
    for method in ("nablamimic", "partymimic", "flashmimic-sprint-88"):
        assert times[method] == []
    for cut, field, bad in [
        ("600", "seconds", 0),
        ("1200", "policy_sha256", "0" * 64),
        ("1800", "checkpoint_sha256", "1" * 64),
        ("1800", "flat_summary_sha256", "2" * 64),
    ]:
        altered = deepcopy(panels)
        altered[cut]["policies"][0][field] = bad
        with pytest.raises(ValueError):
            terrain_study.match(ROOT, altered)
    flash = next(p for p in panels["1800"]["policies"] if p["method"] == "flashmimic-sprint-88")
    flash["ledger_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        terrain_study.match(ROOT, panels)


def test_terrain_overview_uses_full_scale_and_keeps_unreached_times_missing():
    for mobile in (False, True):
        table = [
            {"method": name, "cutoff_s": t, "core_rate": 0.5, "t100_median_s": "" if i else "87.70"}
            for i, name in enumerate(terrain_study.METHODS)
            for t in (600, 1200, 1800)
        ]
        body = terrain_study.render(table, mobile=mobile)
        root = xml.fromstring(body)
        assert root.get("viewBox")
        assert body.count("50.0%") == 15
        assert body.count("Not reached") == 4
        assert "87.70 s" in body and "0.00 s" not in body
