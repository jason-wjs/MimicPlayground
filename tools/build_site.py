"""Publish a small, static Budget30 view of the release explorer."""

import csv
import json
import math
from html import escape
from pathlib import Path
from shutil import copyfile
from statistics import median

from mimicplayground.dashboard import PLACEHOLDER, TRACKER_COLORS
from tools.readme_chart import SEEDS, TRACKERS
from tools.replay_study import study

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
ASSETS = ("style.css", "g1.webp", "icon.svg", "icon.png", "social.jpg", "UNITREE-LICENSE.txt")
CREDIT = ' <a href="https://bones.studio/">Motion Data by Bones Studio</a>'


def results(explorer):
    payload = json.loads(explorer.split(PLACEHOLDER)[1].split("</script>")[0])
    (group,) = [
        g
        for g in payload["groups"]
        if (g["scope"], g["recipe"], g["cohort"]) == ("bones129k", "budget30", "comparison")
    ]
    speed = {s["run"]: s["milestones"]["100"] for s in group["speed"]}
    rows = {}
    for r in group["fixed"]:
        name = escape(TRACKERS.get(r["method"], r["method"]))
        seeds = rows.setdefault(name, {})
        if r["seed"] in seeds or r["count"] != 129514:
            raise ValueError("Expected a single full-library result per seed")
        seeds[r["seed"]] = (speed[r["run"]], r["mpjpe_mm"], r["failed"])
    if not rows or any(sorted(s) != list(SEEDS) for s in rows.values()):
        raise ValueError("Publish only complete formal seed groups")
    return {m: [s[i] for i in SEEDS] for m, s in rows.items()}


def tone(name):
    return TRACKER_COLORS.get(name.lower(), ("#50606b",))[0]


def failure_range(seeds):
    counts = [failed for _, _, failed in seeds]
    lo, hi = min(counts), max(counts)
    return f"{lo:,}–{hi:,}" if lo != hi else f"{lo:,}"


def scatter(rows):
    """One point per training run. Only certified times have a position on the log axis."""
    runs = [seed for seeds in rows.values() for seed in seeds]
    times = [t["seconds"] for t, _, _ in runs if t["status"] == "certified"]
    start = min([30, *times])
    low = max(0, 5 * math.floor((min(e for _, e, _ in runs) - 1) / 5))
    high = 5 * math.ceil((max(e for _, e, _ in runs) + 1) / 5)

    def x(seconds):
        return 100 * math.log(seconds / start) / math.log(1800 / start)

    def y(error):
        return 100 * (high - error) / (high - low)

    grid = "".join(
        f'<div class="level" style="top:{y(e):.4f}%"><span>{e}</span></div>' for e in range(low, high + 1, 5)
    )
    timed = [
        f'<div class="tick" style="left:{x(t):.4f}%"><span>{label}</span></div>'
        for t, label in [
            (start, f"{start:g}s"),
            (60, "1m"),
            (120, "2m"),
            (300, "5m"),
            (600, "10m"),
            (1800, "30m"),
        ]
    ]
    untimed = []
    for name, seeds in rows.items():
        for certified, panel in [(True, timed), (False, untimed)]:
            points = []
            for i, (t, error, failed) in enumerate(seeds, 1):
                if (t["status"] == "certified") != certified:
                    continue
                time = f"{t['seconds']:.2f} s" if certified else t["status"].replace("_", " ")
                left = x(t["seconds"]) if certified else i * 25
                top = y(error)
                points.append((left, top))
                tip = f"{name} · seed {i} · {time} · {error:.2f} mm · {failed:,} final failures"
                panel.append(
                    f'<span class="point" role="img" tabindex="0" aria-label="{tip}" '
                    f'style="--tone:{tone(name)};left:{left:.4f}%;top:{top:.4f}%"></span>'
                )
            if points:
                left = median(p[0] for p in points) if certified else 50
                if len(points) < len(seeds):
                    summary = f"{len(points)} of {len(seeds)} seeds"
                elif certified:
                    seconds = median(t["seconds"] for t, _, _ in seeds)
                    error = median(e for _, e, _ in seeds)
                    summary = (
                        f'<span class="speed">{seconds:.2f} s median</span>'
                        f'<span class="quality">{error:.2f} mm median</span>'
                    )
                else:
                    summary = f"{failure_range(seeds)} final failures"
                top = median(p[1] for p in points)
                side = "above" if top > 35 else "below"
                panel.append(
                    f'<b class="tag {side}" style="color:{tone(name)};left:clamp(3em,{left:.3f}%,100% - 3em);'
                    f'top:{top:.3f}%">{name}<small>{summary}</small></b>'
                )
    return f"""
    <section class="overview" aria-label="Training time and final tracking error">
      <div class="legend"><strong>Final local MPJPE (mm) ↓</strong><span>Each dot is one seed</span></div>
      <div class="plot">
        {grid}
        <div class="timed">{"".join(timed)}</div>
        <div class="untimed">{"".join(untimed)}</div>
      </div>
      <div class="axes"><span>First full pass · log scale</span><span>No certified time<br>Seeds 1 · 2 · 3</span></div>
    </section>"""


def chart(rows, metric):
    speed = metric == "speed"
    unit = "s" if speed else "mm"
    times = {
        m: [t["seconds"] for t, _, _ in seeds if t["status"] == "certified"] for m, seeds in rows.items()
    }
    errors = {m: median(e for _, e, _ in seeds) for m, seeds in rows.items()}
    passes = {m: median(v) for m, v in times.items() if len(v) == len(SEEDS)}
    scores = passes if speed else errors
    ranked = {m: v for m, v in scores.items() if speed or all(f == 0 for _, _, f in rows[m])}
    best = min(ranked.values(), default=None)
    winners = [m for m in ranked if ranked[m] == best]
    headline = "Fastest full coverage" if speed else "Lowest error with 3/3 passes"
    caption = "Median of three training runs" if speed else "Median local MPJPE at the final save"
    hero = f"{best:.2f}<small>{unit}</small>" if best is not None else "—"
    body, detail = [], []
    for name in sorted(rows, key=lambda m: (scores.get(m, math.inf), errors[m])):
        seeds = rows[name]
        label = f'<span class="key" style="background:{tone(name)}"></span>{name}'
        n = len(times[name])
        time = f"{passes[name]:.2f} s" if name in passes else f"{n}/3 certified"
        if not n and all(t["status"] == "not_reached" for t, _, _ in seeds):
            time = "Not reached"
        body.append(
            f"<tr><td>{label}</td><td>{time}</td><td>{errors[name]:.2f} mm</td>"
            f"<td>{failure_range(seeds)}</td></tr>"
        )
        cells = []
        for t, error, failed in seeds:
            status = f"{t['seconds']:.2f} s" if t["status"] == "certified" else t["status"].replace("_", " ")
            cells.append(f"<td>{status}<span>{error:.2f} mm</span><span>{failed:,} failed</span></td>")
        detail.append(f"<tr><td>{label}</td>{''.join(cells)}</tr>")
    return f"""
    <div class="record {metric}">
      <h2>{headline}</h2><strong>{hero}</strong>
      <p><b>{" · ".join(winners) or "No qualifying tracker"}</b><br>{caption}</p>
    </div>
    <div class="chart {metric}">
      <table aria-label="Results ordered by {"first pass" if speed else "final error"}">
        <thead><tr><th>Tracker</th><th>First pass</th><th>Final MPJPE</th><th>Final failures</th></tr></thead>
        <tbody>{"".join(body)}</tbody>
      </table>
      <p>First pass is the median training time to cover all 129,514 motions. All three seeds must qualify.
      Final MPJPE (median) and failures (range) use each run’s last save by 30 minutes.
      Failed motions contribute only the frames they ran. The quality headline requires zero final failures in all three runs.</p>
      <details><summary>Inspect each seed</summary>
        <table><thead><tr><th>Tracker</th><th>Seed 1</th><th>Seed 2</th><th>Seed 3</th></tr></thead>
          <tbody>{"".join(detail)}</tbody></table>
      </details>
    </div>"""


def study_page(header):
    def read(path):
        with (ROOT / "benchmarks" / path).open() as stream:
            return list(csv.DictReader(stream))

    values = study(
        read("mjwarp_g1/budget30.csv"),
        read("mjwarp_g1/parity.csv"),
        read("mjwarp_g1/curve.csv"),
        read("flashmimic_g1_v1/full.csv"),
        read("flashmimic_g1_v1/cpu_budget30.csv"),
        read("mjwarp_g1/first.csv"),
    )
    page = (SITE / "study.html").read_text()
    for key, value in dict(values, HEADER=header).items():
        page = page.replace(f"<!-- {key} -->", value)
    return page


def write_page(path, content):
    # Empty template slots can leave indentation on otherwise blank lines.
    path.write_text("\n".join(line.rstrip() for line in content.split("\n")))


def build(dest):
    dest.mkdir(parents=True, exist_ok=True)
    explorer = (ROOT / "benchmarks/index.html").read_text()
    rows = results(explorer)
    home = (SITE / "index.html").read_text()
    header = home[home.index("<header>") : home.index("</header>") + len("</header>")]

    def active(page):
        link = f'href="{page}"'
        return header.replace(' aria-current="page"', "").replace(link, link + ' aria-current="page"')

    write_page(dest / "study.html", study_page(active("study.html")))
    charts = scatter(rows) + chart(rows, "speed") + chart(rows, "quality")
    write_page(dest / "index.html", home.replace("<!-- RESULTS -->", charts))
    # Keep the release itself byte-for-byte offline. Only the hosted copy gets site navigation.
    css = """
    header{height:auto;padding-block:20px}
    header a{color:inherit;text-decoration:none}
    header a:hover{text-decoration:underline}
    .wordmark,header [role=navigation]{display:flex;align-items:center;gap:clamp(9px,2vw,24px)}
    .wordmark{gap:10px;font-weight:750;letter-spacing:-1px;font-size:22px}
    header [role=navigation]{font-size:clamp(11px,3.3vw,15px);flex-wrap:wrap}
    header [aria-current]{color:var(--accent);font-weight:700}
    @media(max-width:480px){
      header [role=navigation]{width:100%;display:grid;grid-template-columns:repeat(3,max-content);
        justify-content:space-between;gap:8px;font-size:13px}
    }
    /* WebKit includes the full option text in scrollWidth even with a narrow control. */
    label.stacked select{contain:paint}
    @media(max-width:360px){#morphPatterns thead th{font-size:10px}}
    nav{flex-wrap:wrap;row-gap:0}
    nav a{white-space:nowrap}
    """
    explorer = (
        explorer[: explorer.index("<header>")]
        + active("explorer.html")
        + explorer[explorer.index("</header>") + len("</header>") :]
    )
    icons = "".join(line for line in home.splitlines(True) if 'icon" href="icon.' in line)
    explorer = explorer.replace("</style>", css + "</style>\n" + icons, 1).replace(
        "</footer>", CREDIT + "</footer>", 1
    )
    # The offline page loads nothing. The hosted copy may load its own icon.
    explorer = explorer.replace("default-src 'none'", "default-src 'none'; img-src 'self'", 1)
    (dest / "explorer.html").write_text(explorer)
    for name in ASSETS:
        copyfile(SITE / name, dest / name)
    (dest / ".nojekyll").touch()


if __name__ == "__main__":
    build(ROOT / "build/pages")
