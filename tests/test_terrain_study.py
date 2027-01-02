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


def test_checked_in_terrain_report_reproduces_from_public_aggregates(tmp_path):
    from mimicplayground.compare import read
    from mimicplayground.terrain import release

    study = ROOT / "terrain_g1_dev_v1"
    assert release.verify(study)["trials"] == 149760
    data = read(study / "summary.json")
    assert data["manifest_sha256"] == "5fe6096ea44a2b0013552dfac13dd8123b11cf7f6a5080b5980345fdceebcb72"
    assert data["selection_sha256"] == "8fd98d2a2982119ad35e87c374a32602a0dd7603886282e948d9b3e254f1183c"
    assert data["coverage"]["selected_actors"] == 203
    assert data["coverage"]["compatible_groups"] == 1037
    assert data["coverage"]["reasons"]["eligible"] == 2733
    panels = data["panels"]
    assert sum(p["v1_flat_checks"] for panel in panels.values() for p in panel["policies"]) == 11520
    assert panels["1800"]["core_with_flat"] == 34560
    assert panels["1800"]["cells"]["core"]["shared"]["means"] is None
    for t, expected in [("600", 53), ("1200", -28), ("1800", -120)]:
        contrast = panels[t]["core_contrasts"][0]
        assert (contrast["left"], contrast["right"]) == ("xmimic", "mimicnow")
        assert contrast["left_only"] - contrast["right_only"] == expected
    terrain_study.write(ROOT, study, tmp_path)
    for name in ("overview.csv", "transfer.svg", "transfer-mobile.svg"):
        assert (tmp_path / name).read_bytes() == (study / name).read_bytes()
    assert release.dashboard(study, tmp_path / "local.html")["diagnostic_only"]


def test_contact_sensitivity_totals_match_the_final_study():
    from collections import Counter

    from mimicplayground.compare import read
    from tools.terrain_contacts import table

    study = ROOT / "terrain_g1_dev_v1"
    panel = read(study / "summary.json")["panels"]["1800"]
    with (study / "contact-sensitivity.csv").open() as f:
        rows = list(csv.DictReader(f))
    counts = Counter({(r["method"], r["scene"]): int(r["body_only"]) for r in rows if r["scene"] != "core"})
    assert rows == [{k: str(v) for k, v in row.items()} for row in table(panel, counts)]
    for scene, expected in [("up-2", (86, 321, 78)), ("down-2", (1467, 1995, 1627))]:
        selected = [r for r in rows if r["scene"] == scene]
        assert (
            tuple(sum(int(r[col]) for r in selected) for col in ("passed", "body_primary", "body_only"))
            == expected
        )
