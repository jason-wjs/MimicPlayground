"""Keep the online leaderboard and the offline explorer on the same release."""

import csv
import re
from statistics import median

from mimicplayground.dashboard import TRACKER_COLORS
from tools.build_site import ASSETS, CREDIT, ROOT, build, chart, results, scatter


def test_published_site(tmp_path):
    build(tmp_path)
    home = (tmp_path / "index.html").read_text()
    for page in (home, (tmp_path / "study.html").read_text()):
        assert not re.search(r"[ \t]+$", page, re.MULTILINE)
    explorer = (tmp_path / "explorer.html").read_text()
    rows = {key.lower(): value for key, value in results(explorer).items()}
    assert (
        explorer.replace(CREDIT, "", 1).split("</header>", 1)[1]
        == (ROOT / "benchmarks/index.html").read_text().split("</header>", 1)[1]
    )
    for page in (home, explorer):
        assert 'rel="icon" href="icon.svg"' in page and CREDIT.strip() in page
    assert "img-src 'self'" in explorer
    # The runner is the policy behind the headline time.
    assert f"seed 3 after {rows['xmimic'][2][0]['seconds']:.2f} s" in home
    for path in ASSETS:
        assert path in home and (tmp_path / path).stat().st_size
    base = ROOT / "benchmarks/budget30_g1_v1/comparison"
    with (base / "fixed_budget.csv").open() as f:
        fixed = list(csv.DictReader(f))
    with (base / "speedrun.csv").open() as f:
        speed = {r["run"]: r for r in csv.DictReader(f)}
    assert len(fixed) == len(speed) == 3 * len(rows)
    assert home.count('class="point"') == len(fixed)
    assert home.count('class="point"') - home.split('<div class="untimed">')[1].count('class="point"') == sum(
        row["t100_status"] == "certified" for row in speed.values()
    )
    for r in fixed:
        color = TRACKER_COLORS[r["method"]][0]
        assert f"--tone:{color}" in home and color in explorer
        seeds = rows[r["method"].lower()]
        t, error, failed = seeds[int(r["seed"]) - 1]
        assert error == float(r["mpjpe_mm"]) and failed == int(r["failed"])
        run = speed[r["run"]]
        assert t["status"] == run["t100_status"]
        if t["status"] == "certified":
            assert t["seconds"] == float(run["t100_seconds"])
        assert f"{median(x[1] for x in seeds):.2f} mm" in home


def test_headlines_require_all_seeds():
    success = ({"status": "certified", "seconds": 110}, 18, 0)
    miss = ({"status": "not_reached"}, 6, 1)
    rows = {"Fast": [success, success, miss], "Steady": [success] * 3}
    for metric in ["speed", "quality"]:
        view = chart(rows, metric)
        assert "<b>Steady</b>" in view
        assert "No qualifying tracker" in chart({"Fast": rows["Fast"]}, metric)


def test_no_markdown_links_to_html_source():
    paths = [ROOT / "README.md", *(ROOT / "docs").glob("*.md"), *(ROOT / "benchmarks").rglob("*.md")]
    for path in paths:
        assert not re.search(r"\]\((?:\.\./)?(?:benchmarks/)?index\.html", path.read_text()), path


def test_overview_distinguishes_certification_and_final_failures():
    seeds = [
        ({"status": "certified", "seconds": 60}, 12.6, 3),
        ({"status": "unresolved", "observed_s": 80}, 12.5, 0),
        ({"status": "not_reached"}, 12.7, 217),
    ]
    rows = {"Tracker": seeds}
    timed, untimed = scatter(rows).split('<div class="untimed">')
    assert timed.count('class="point"') == 1
    assert "seed 1 · 60.00 s · 12.60 mm · 3 final failures" in timed
    assert untimed.count('class="point"') == 2
    assert "seed 2 · unresolved" in untimed and "seed 3 · not reached" in untimed
    table = chart(rows, "speed")
    assert "1/3 certified" in table and "0–217" in table
    assert "No qualifying tracker" in table
