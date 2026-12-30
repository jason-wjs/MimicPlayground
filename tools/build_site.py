"""Publish a small, static Budget30 view of the release explorer."""

import json
import math
from html import escape
from pathlib import Path
from shutil import copyfile
from statistics import median

from mimicplayground.dashboard import PLACEHOLDER
from tools.readme_chart import SEEDS, TRACKERS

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


def chart(rows, metric):
    speed = metric == "speed"
    unit = "s" if speed else "mm"
    values = {m: [t.get("seconds") if speed else error for t, error, _ in seeds] for m, seeds in rows.items()}
    limit = 1800 if speed else 10 * math.ceil(max(map(max, values.values())) / 10)
    ticks = [f"left:{i * 25}%" for i in range(5)]
    scale = "".join(f'<span style="{x}">{limit * i / 4:g}</span>' for i, x in enumerate(ticks))
    grid = "".join(f'<i style="{x}"></i>' for x in ticks)
    scores = {m: median(v) for m, v in values.items() if None not in v}
    failures = {m: max(r[2] for r in seeds) for m, seeds in rows.items()}
    ranked = sorted(scores[m] for m in scores if speed or failures[m] == 0)
    winners = [m for m in scores if ranked and scores[m] == ranked[0] and (speed or not failures[m])]
    headline = "Fastest full coverage" if speed else "Lowest error with 3/3 passes"
    caption = "Median of three training runs" if speed else "Median local MPJPE at the final save"
    hero = f"{ranked[0]:.2f}<small>{unit}</small>" if ranked else "—"
    label = "Training time" if speed else "Local MPJPE"
    last = "Passed" if speed else "Max fails"
    note = (
        "A pass requires all 129,514 motions. Only certified first passes count. "
        "A median requires all three seeds to qualify within 1,800 s."
        if speed
        else "The last save within 1,800 s counts. Max fails is the worst seed’s nominal failure count. "
        "Error includes executed frames of failed motions. The headline requires zero failures in every seed."
    )
    body, detail = [], []
    for method in sorted(values, key=lambda m: (scores.get(m, math.inf), m)):
        series = values[method]
        score = f"{scores[method]:.2f} {unit}" if method in scores else "—"
        summary = f"{3 - series.count(None)} / 3" if speed else f"{failures[method]:,}"
        dots, cells = [], []
        for i, v in enumerate(series):
            status, _, failed = rows[method][i]
            text = status["status"].replace("_", " ") if v is None else f"{v:.2f} {unit}"
            counts = "" if speed else f"<span>{failed:,} failed</span>"
            cells.append(f"<td>{text}{counts}</td>")
            if v is not None:
                mark = "middle" if v == scores.get(method) else ""
                dots.append(
                    f'<span class="{mark}" title="Seed {i + 1} · {text}" '
                    f'style="top:{30 + i * 20}%;left:{100 * v / limit:.4f}%"></span>'
                )
        body.append(
            f'<tr><td>{method}</td><td class="lane">{grid}{"".join(dots)}</td>'
            f"<td>{score}</td><td>{summary}</td></tr>"
        )
        detail.append(f"<tr><td>{method}</td>{''.join(cells)}</tr>")
    return f"""
    <div class="record {metric}">
      <h2>{headline}</h2><strong>{hero}</strong>
      <p><b>{" · ".join(winners) or "No qualifying tracker"}</b><br>{caption}</p>
    </div>
    <div class="chart {metric}">
      <div class="legend"><span>{label} ({unit}) · lower is better</span><span>Seeds 1–3 ↓　<b>● Median</b></span></div>
      <table aria-label="{label}">
        <thead><tr><th>Tracker</th><th><div class="scale">{scale}</div></th>
          <th>Median</th><th>{last}</th></tr></thead>
        <tbody>{"".join(body)}</tbody>
      </table>
      <p>{note}</p>
      <details><summary>Inspect each seed</summary>
        <table><thead><tr><th>Tracker</th><th>Seed 1</th><th>Seed 2</th><th>Seed 3</th></tr></thead>
          <tbody>{"".join(detail)}</tbody></table>
      </details>
    </div>"""


def build(dest):
    dest.mkdir(parents=True, exist_ok=True)
    explorer = (ROOT / "benchmarks/index.html").read_text()
    rows = results(explorer)
    home = (SITE / "index.html").read_text()
    charts = chart(rows, "speed") + chart(rows, "quality")
    (dest / "index.html").write_text(home.replace("<!-- RESULTS -->", charts))
    # Keep the release itself byte-for-byte offline. Only the hosted copy gets site navigation.
    header = home[home.index("<header>") : home.index("</header>")]
    header = header.replace(' aria-current="page"', "").replace(">Explorer", ' aria-current="page">Explorer')
    css = """
    header{height:auto;padding-block:20px}
    header a{color:inherit;text-decoration:none}
    header a:hover{text-decoration:underline}
    .wordmark,header [role=navigation]{display:flex;align-items:center;gap:clamp(9px,2vw,24px)}
    .wordmark{gap:10px;font-weight:750;letter-spacing:-1px;font-size:22px}
    header [role=navigation]{font-size:clamp(11px,3.3vw,15px);flex-wrap:wrap}
    header [aria-current]{color:var(--c3);font-weight:700}
    nav{flex-wrap:wrap;row-gap:0}
    nav a{white-space:nowrap}
    """
    explorer = explorer[: explorer.index("<header>")] + header + explorer[explorer.index("</header>") :]
    icons = "".join(line for line in home.splitlines(True) if 'icon" href="icon.' in line)
    explorer = explorer.replace("</style>", css + "</style>\n" + icons, 1).replace("</footer>", CREDIT + "</footer>", 1)
    # The offline page loads nothing. The hosted copy may load its own icon.
    explorer = explorer.replace("default-src 'none'", "default-src 'none'; img-src 'self'", 1)
    (dest / "explorer.html").write_text(explorer)
    for name in ASSETS:
        copyfile(SITE / name, dest / name)
    (dest / ".nojekyll").touch()


if __name__ == "__main__":
    build(ROOT / "build/pages")
