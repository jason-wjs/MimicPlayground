"""Keep the README's two BONES plots tied to complete final replays."""

import csv
import sys
from pathlib import Path
from statistics import median
from xml.etree import ElementTree

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import readme_chart

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"


@pytest.mark.parametrize("mobile", [False, True])
def test_every_mark_matches_the_public_csv_and_gaps_remain_empty(mobile):
    document = readme_chart.render(BENCH, mobile=mobile)
    filename = readme_chart.filename(mobile)
    assert (BENCH / filename).read_text() == document
    assert f"benchmarks/{filename}" in (ROOT / "README.md").read_text()
    svg = ElementTree.fromstring(document)
    assert not svg.findall(".//{*}script") and "href=" not in document
    groups = {g.get("id"): g for g in svg.findall("./{*}g") if g.get("id")}
    assert set(groups) == {"official", "budget30"}
    for recipe, group in groups.items():
        path = BENCH / (recipe + "_g1_v1") / "comparison/fixed_budget.csv"
        with path.open() as f:
            records = list(csv.DictReader(f))
        rows = {g.get("data-method"): g for g in group.findall("./{*}g")}
        assert all(r["method"] in rows for r in records)
        for method, row in rows.items():
            seeds = {int(r["seed"]): r for r in records if r["method"] == method}
            failures = [t.text for t in row.findall("./{*}text[@data-value='failed']")]
            assert failures == [f"{int(seeds[i]['failed']):,}" if i in seeds else "—" for i in (1, 2, 3)]
            bars = {b.get("data-value"): b for b in row.findall("./{*}rect[@data-value]")}
            if len(seeds) < 3:
                assert not bars
                assert f"{len(seeds)} of 3" in "".join(row.itertext())
                continue
            assert set(bars) == {"seconds", "mpjpe_mm"}
            for key, bar in bars.items():
                value = median(float(r[key]) for r in seeds.values())
                text = row.find(f"./{{*}}text[@data-value='{key}']").text
                assert float(text.replace(",", "")) == pytest.approx(value, abs=0.00501)
                ratio = float(bar.get("width")) / float(bar.get("data-span"))
                assert ratio == pytest.approx(value / float(bar.get("data-max")), abs=1e-5)


def test_requires_a_complete_formal_trio_for_medians_and_no_mixing_calibration():
    row = {"method": "myalgo", "seed": 1, "failed": 4, "mpjpe_mm": 12, "seconds": 41}
    assert readme_chart.summarize([row, row | {"seed": 3}]) == {"failed": [4, None, 4]}
    for bad in [row, row | {"seed": 0}, row | {"seed": 4}, row | {"seed": True}]:
        with pytest.raises(ValueError):
            readme_chart.summarize([row, bad])
    three = [row | {"seed": i, "seconds": x} for i, x in enumerate([1780, 100, 1640], start=1)]
    assert readme_chart.summarize(three)["seconds"] == 1640
