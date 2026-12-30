"""Optional browser checks for a locally generated offline explorer. Requires Playwright and Firefox."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median


def check_pose_target(page, group, layout):
    rows = group.get("pose_target")
    panel = page.locator("#poseTarget")
    assert panel.is_visible() == bool(rows)
    if not rows:
        return
    if not panel.evaluate("element=>element.open"):
        panel.locator("summary").click()
    observed = group["pose_tail"]["p95_mm"]

    def cells(body, index):
        return panel.locator(f"#{body} tr").nth(index).locator("td").all_text_contents()

    shifts = ("1", "2", "5", "10")
    for key in ("all", "below55", "below75"):
        page.locator("#poseRegion").select_option(key)
        for i, row in enumerate(rows):
            target = row["groups"][key]
            assert cells("poseCuts", i) == [
                f"{row['common']:,}",
                f"{target['selected']:,}",
                f"{target['minimum']['amount']:,}" if target["minimum"] else "—",
                f"{target['uniform']['amount'] / 10:.1f}" if target["uniform"] else "—",
            ]
        for change in (*shifts, "zero_mm", "best_pair_mm"):
            panel.locator("#poseChange").select_option(change)
            passes = 0
            for i, row in enumerate(rows):
                target = row["groups"][key]
                q = target["shifts_mm"][shifts.index(change)] if change in shifts else target[change]
                ok = q <= row["limit_mm"]
                passes += ok
                assert cells("poseLimits", i) == [
                    f"{observed[i][0]:.2f}",
                    f"{row['limit_mm']:.2f}",
                    f"{q:.2f}",
                    "Yes" if ok else "No",
                ]
            assert panel.locator("#poseScenario").inner_text().startswith(f"{passes} of {len(rows)} seeds")
        layout()
    panel.locator("summary").click()


def check_pose_tail(page, data, layout):
    assert page.locator("#poseTail").is_visible() == bool(data)
    if not data:
        return

    def verify(selector, expected):
        actual = page.locator(selector + " tr").evaluate_all(
            "rows=>rows.map(r=>Array.from(r.querySelectorAll('td'),c=>c.textContent))"
        )
        assert len(actual) == len(expected)
        for row, (base, two, three) in zip(actual, expected, strict=True):
            assert row[:3] == [f"{x:,}" for x in (base, two, three)]
            if base:
                assert abs(float(row[-1].removesuffix("%")) - 100 * two / base) < 0.05001
            else:
                assert row[-1] == "—"

    assert f"{data['common']:,}" in page.locator("#poseSample").inner_text()
    for cutoff in ("fixed25", "p95"):
        page.locator("#poseReference").select_option(cutoff)
        reference = page.locator("#poseCutoffs").inner_text()
        if cutoff == "p95":
            for _, value in data["p95_mm"]:
                assert f"{value:.2f} mm" in reference
        else:
            assert "25 mm in every seed" in reference
        bins = data[cutoff]
        totals = [[sum(sum(r[j][k:]) for r in bins) for k in range(3)] for j in (1, 2, 3)]
        verify("#poseTotals", totals)
        for j, by in ((3, "height"), (2, "duration"), (1, "duration"), (1, "height")):
            page.locator("#poseWhich").select_option(str(j))
            page.locator("#poseSplit").select_option(by)
            groups = [bins[i::4] if by == "height" else bins[4 * i : 4 * i + 4] for i in range(4)]
            rows = [
                [sum(r[0] for r in g), sum(sum(r[j][1:]) for r in g), sum(r[j][2] for r in g)] for g in groups
            ]
            verify("#poseGroups", rows)
            assert sum(row[1] for row in rows) == totals[j - 1][1]
        layout()


def check_stress(page, detail, keep, layout):
    tables = detail.get("stress_overlap", {})
    active = {row["method"] for row in keep}
    tables = {m: rows for m, rows in tables.items() if m in active}
    assert page.locator("#stress").is_visible() == bool(tables)
    if not tables:
        return
    for unit in ("seed", "1", "2", "3", "all"):
        page.locator("#stressUnit").select_option(unit)
        expected = []
        for method, rows in tables.items():
            seeds = [r["seed"] for r in keep if r["method"] == method] if unit == "seed" else [None]
            for seed in seeds:
                a = b = both = neither = 0
                for nominal, delay, dr, n in rows:
                    if unit.isdigit():
                        outcomes = (
                            [] if nominal else [(delay.bit_count() >= int(unit), dr.bit_count() >= int(unit))]
                        )
                    else:
                        outcomes = [
                            (delay & bit, dr & bit)
                            for bit in ([1 << (seed - 1)] if seed else [1, 2, 4])
                            if not nominal & bit
                        ]
                    for first, second in outcomes:
                        if first and second:
                            both += n
                        elif first:
                            a += n
                        elif second:
                            b += n
                        else:
                            neither += n
                expected.append([a + b + both + neither, a, both, b, neither])
        actual = page.locator("#stressRows tr").evaluate_all(
            "rows => rows.map(r => Array.from(r.querySelectorAll('td'), c => c.textContent))"
        )
        assert sorted([int(cell.replace(",", "")) for cell in row[:5]] for row in actual) == sorted(expected)
        for row in actual:
            _, a, both, b, _, missed_b, missed_a = row
            for only, text in [(b, missed_b), (a, missed_a)]:
                k, total = int(only.replace(",", "")), int(both.replace(",", ""))
                if k + total:
                    assert abs(float(text.rstrip("%")) - 100 * k / (k + total)) < 0.051
                else:
                    assert text == "—"
        assert page.locator("#stressBars .devBar").count() == len(actual)
        layout()


def check_exposure(page, tables, index):
    split = index >= 0
    assert page.locator("#exposureLegend").is_visible() == split
    expected = []
    for table in tables:
        for s in table.values():
            n, early = s["windows"][index] if split else (s["clips"], s["failed"])
            late = s["later"][index] if split else 0
            shorter = s["failed"] - early - late
            assert 0 <= late <= n - early and 0 <= shorter <= s["clips"] - n
            counts = [f"{early:,} / {n:,}" if n else "—"]
            if split:
                counts.extend([f"{late:,}" if n else "—", f"{shorter:,}"])
            counts.append(f"{s['failed']:,}")
            expected.append(counts)
    actual = page.locator("#exposureRows tr").evaluate_all(
        "rows => rows.map(r => Array.from(r.children).slice(2,-2).map(c=>c.textContent))"
    )
    assert sorted(actual) == sorted(expected)
    segments = page.locator("#exposureBars .measure").evaluate_all(
        "bars => bars.map(b => Array.from(b.children).map(c=>parseFloat(c.style.width)))"
    )
    assert len(segments) == len(actual)
    rates = []
    for row in actual:
        n = 0 if row[0] == "—" else int(row[0].split(" / ")[1].replace(",", ""))
        values = row[:2] if split else row[:1]
        rates.append([int(s.split(" / ")[0].replace(",", "")) / n if n else 0 for s in values])
    maximum = max(map(sum, rates)) or 1
    for widths, values in zip(segments, rates, strict=True):
        for width, rate in zip(widths, values, strict=True):
            assert abs(width - rate * 100 / maximum) < 0.001


def check_retention(page, rows, data):
    times = {(r["method"], r["seed"]): r["checkpoint_s"] for r in rows}
    ordered = [times[m, s] for m in ("xmimic", "mimicnow", "partymimic") for s in (1, 2, 3)]
    for metric in ("failures", "seconds", "root_xy_cm", "mpjpe_mm"):
        page.locator("#retentionMetric").select_option(metric)
        failures = metric == "failures"
        sample = page.locator("#retentionSample")
        assert sample.is_disabled() == (metric in ("seconds", "failures"))
        for subset in ["all"] if sample.is_disabled() else ["all", "common"]:
            if sample.is_enabled():
                sample.select_option(subset)
                n = data["common_clips"] if subset == "common" else data["clips"]
                assert f"{n:,} of {data['clips']:,}" in page.locator("#retentionScope").inner_text()
            if failures:
                expected = [
                    [lost, recovered, both, lost - recovered]
                    for lost, recovered, both in zip(
                        data["lost"], data["recovered"], data["both_failed"], strict=True
                    )
                ]
            elif metric != "seconds" and not data[subset]:
                expected = [[None, None, None] for _ in range(9)]
            else:
                left, right = (
                    (data["seconds"], ordered)
                    if metric == "seconds"
                    else (data[subset]["bones"][metric], data[subset]["full"][metric])
                )
                expected = [[a, b, b - a] for a, b in zip(left, right, strict=True)]
            for mode in ("seeds", "summary"):
                page.locator("#retentionMode").select_option(mode)
                actual = page.locator("#retentionRows tr").evaluate_all(
                    "rs => rs.map(r=>Array.from(r.querySelectorAll('td'), c=>c.textContent))"
                )
                if mode == "summary":
                    aggregate = sum if failures else mean
                    expected = [
                        [
                            aggregate(c) if c[0] is not None else None
                            for c in zip(*expected[i : i + 3], strict=True)
                        ]
                        for i in (0, 3, 6)
                    ]
                for row, reference in zip(actual, expected, strict=True):
                    for value, n in zip(row, reference, strict=True):
                        if n is None:
                            assert value == "—"
                        else:
                            assert abs(float(value.replace(",", "")) - n) <= (0 if failures else 0.00501)
                assert page.locator("#retention .grid").evaluate("el => el.scrollWidth <= el.clientWidth")


def check_shared_errors(page, rows, errors):
    runs = {(r["method"], r["seed"]): r for r in rows}
    for source in ("motion_decode", "100style", "bones_seed", "library"):
        page.locator("#errorSource").select_option(source)
        data = errors[source]
        for sample in ("all", "common"):
            page.locator("#errorSample").select_option(sample)
            n = data["common_clips"] if sample == "common" else data["clips"]
            assert f"{n:,} of {data['clips']:,}" in page.locator("#errorScope").inner_text()
            expected = []
            for m, method in enumerate(("xmimic", "mimicnow", "partymimic")):
                for seed in range(1, 4):
                    i = m * 3 + seed - 1
                    run = runs[method, seed]
                    failures = run["failure_timing"]["nominal"]
                    blocks = failures.values() if source == "library" else [failures[source]]
                    values = [run["checkpoint_s"], sum(b["failed"] for b in blocks)]
                    for key in ("mpjpe_mm", "root_xy_cm"):
                        values.append(data[sample][key][i] if n else None)
                    expected.append(values)
            for mode in ("seeds", "median"):
                page.locator("#errorMode").select_option(mode)
                actual = page.locator("#errorRows tr").evaluate_all(
                    "rows => rows.map(r => Array.from(r.querySelectorAll('td'), c => c.textContent))"
                )
                if mode == "median":
                    expected = [
                        [
                            median(col) if col[0] is not None else None
                            for col in zip(*expected[i : i + 3], strict=True)
                        ]
                        for i in (0, 3, 6)
                    ]
                for display_row, values in zip(actual, expected, strict=True):
                    for text, number in zip(display_row, values, strict=True):
                        if number is None:
                            assert text == "—"
                        else:
                            assert abs(float(text.replace(",", "")) - number) <= 0.00501
                assert page.locator("#sharedErrors .grid").evaluate("el => el.scrollWidth <= el.clientWidth")


def check_view_links(page, source, groups):
    # Lookup uses stable identifiers. A release may reorder or add experiments.
    last = groups[-1]
    link = page.locator("#viewLink")
    base = f"#board/{last['scope']}/{last['recipe']}/{last['cohort']}/"
    page.goto(source.as_uri() + base + "speed")
    page.locator('[data-view="speed"][aria-pressed=true]').wait_for()
    assert page.locator("#group").input_value() == str(len(groups) - 1)
    assert link.get_attribute("href") == base + "speed"
    page.locator("#seed").select_option(index=1)
    page.locator('[data-view="pareto"]').click()
    assert link.get_attribute("href") == base + "pareto"
    page.goto(source.as_uri() + base + "robust")
    page.locator('[data-view="robust"][aria-pressed=true]').wait_for()
    assert page.locator("#seed").input_value() == "all"
    for i, group in enumerate(groups):
        if not group.get("conditions"):
            continue
        start = f"#board/{group['scope']}/{group['recipe']}/{group['cohort']}/robust"
        page.goto(source.as_uri() + start)
        page.wait_for_function("i=>document.getElementById('group').value===String(i)", arg=i)
        nav = page.locator("#conditionLinks")
        nav.wait_for()
        for target in (
            "conditions",
            "stress",
            "seedRepeat",
            "nablaOrder",
            "poseTail",
            "poseTarget",
            "methodPairBlock",
        ):
            route = start + "/" + target
            item = nav.locator(f"a[href='{route}']")
            panel = page.locator("#" + target)
            assert item.is_visible() == panel.is_visible()
            if not item.is_visible():
                continue
            page.goto(source.as_uri() + route)
            page.wait_for_function("id=>document.activeElement.id===id", arg=target)
            if target == "poseTarget":
                assert panel.evaluate("el=>el.open")
            assert panel.evaluate("el=>Math.abs(el.getBoundingClientRect().top)<innerHeight")
            assert not page.locator("#viewError").is_visible()
        page.locator('[data-view="trade"]').click()
        assert not nav.is_visible()
    page.goto(source.as_uri() + base + "robust/unknown")
    page.locator("#viewError").wait_for()
    page.goto(source.as_uri() + base + "robust")
    page.locator('[data-view="robust"][aria-pressed=true]').wait_for()
    page.goto(source.as_uri() + "#board/unknown/official/comparison/speed")
    page.locator("#viewError").wait_for()
    assert link.get_attribute("href") == base + "robust"
    page.goto(source.as_uri() + "#board/%ZZ")
    assert page.locator("#viewError").is_visible()
    page.goto(source.as_uri() + "#dev")
    page.locator("#viewError").wait_for(state="hidden")
    assert link.get_attribute("href") == base + "robust"
    page.goto(source.as_uri())
    page.locator("#group").select_option(index=0)


def check_draws(page, selected, profile, layout):
    panel = page.locator("#sampling")
    relevant = [r for r in selected if profile in r.get("sampling", {})]
    assert panel.is_visible() == bool(relevant)
    assert page.locator("#sampleRows tr").count() == len(relevant)
    if not relevant:
        return
    if not panel.evaluate("e=>e.open"):
        panel.locator("summary").click()
    matches = [r["sampling"][profile]["agreement"] for r in relevant if "agreement" in r["sampling"][profile]]
    assert page.locator("#sampleAgreement").is_visible() == bool(matches)
    if matches:
        counts = page.locator("#sampleAgreementCounts").inner_text()
        decisions = sum(m["subset_only"] + m["full_only"] for m in matches)
        assert f"{512 * len(matches):,} replay pairs" in counts
        assert f"differed on {decisions:,} pairs" in counts
        changed = sum(m["changed"] for m in matches)
        assert f"differed on {changed:,} pairs" in page.locator("#sampleAgreementErrors").inner_text()
    for size in ("32", "4096", "512"):
        page.locator("#sampleDraw").select_option(size)
        expected = []
        for row in relevant:
            obs = row["sampling"][profile]
            pct = 100 * obs["probability"][size]
            chance = f"{pct:.2f}%"
            if int(size) > obs["count"] - obs["failed"]:
                chance = "100%"
            elif pct >= 99.995:
                chance = ">99.99%"
            minimum = f"{obs['draw_95']:,}" if obs["draw_95"] else "—"
            expected.append(
                [f"{row['profiles'][profile]['failed']:,}", f"{obs['failed']:,}", chance, minimum]
            )
        actual = page.locator("#sampleRows tr").evaluate_all(
            "rows=>rows.map(tr=>Array.from(tr.querySelectorAll('td'),td=>td.textContent))"
        )
        assert sorted(actual) == sorted(expected)
    layout()
    assert panel.locator(".grid").evaluate("e=>e.scrollWidth<=e.clientWidth+1")
    panel.locator("summary").click()


def check_late_history(page, study, seed=None):
    block = page.locator("#lateHistory")
    late = study.get("late")
    assert block.is_visible() == bool(late)
    if not late:
        return
    runs = [r for r in late["runs"] if seed is None or r["seed"] == seed]
    slider = page.locator("#lateSave")
    sizes = len(runs[0]["timeline"])
    assert block.locator(".lateTrack").count() == len(runs)
    assert block.locator(".lateTrack i").count() == len(runs) * sizes
    for key, index in (("Home", 0), ("ArrowRight", 1), ("End", sizes - 1)):
        slider.press(key)
        step = str(late["first_pass"] + index)
        assert slider.input_value() == step
        assert page.locator("#lateNumber").text_content() == step
        assert block.locator(".lateTrack i.active").count() == len(runs)
        for j, row in enumerate(runs):
            entry = row["timeline"][index]
            point = block.locator(".latePoint").nth(j).inner_text()
            assert f"{entry['seconds']:,.2f} s" in point
            for label in ("failed", "lost", "recovered"):
                assert f"{entry[label]} {label}" in point
    assert block.evaluate("el => el.scrollWidth <= el.clientWidth+1")


def check_gain_groups(page, cells):
    for key in ("duration", "height", "both"):
        page.locator("#gainGroupKey").select_option(key)
        if key == "duration":
            groups = [cells[i : i + 4] for i in range(0, 16, 4)]
        elif key == "height":
            groups = [cells[i::4] for i in range(4)]
        else:
            groups = [[c] for c in cells]
        values = page.locator("#gainGroupRows td").all_text_contents()
        assert len(values) == len(groups) * 5
        total, estimate = 0, 0
        for i, group in enumerate(groups):
            n, a, b, both = (sum(col) for col in zip(*group, strict=True))
            observed = values[i * 5 : i * 5 + 5]
            assert observed[:4] == [f"{x:,}" for x in (n, a, b, both)]
            expected = a * b / n if n else 0
            assert abs(float(observed[-1].replace(",", "")) - expected) < 0.00501
            total += both
            estimate += expected
        line = page.locator("#gainExpected").inner_text()
        assert line.startswith(f"{total:,} motions")
        assert abs(float(line.split()[-1][:-1].replace(",", "")) - estimate) < 0.00501


def check_shared_gains(page, root, group):
    for recipe in sorted({p["recipe"] for p in group.get("shared_gains", [])}):
        comparisons = [p for p in group["shared_gains"] if p["recipe"] == recipe]
        route = f"#dev/{group['scope']}/{recipe}/comparison/nominal/failed/sharedGains"
        page.goto(root + route)
        box = page.locator("#sharedGains[open]")
        box.wait_for()
        assert page.locator("#devLinks a[href='" + route + "']").is_visible()
        for i, study in enumerate(comparisons):
            if len(comparisons) > 1:
                page.locator("#gainPair").select_option(str(i))
            assert f"{study['common']:,} of {study['clips']:,}" in page.locator("#gainPairScope").inner_text()
            for width, table in study["tables"].items():
                page.locator("#gainLimit").select_option(width)
                cells = page.locator("#gainMatrix td").all_text_contents()
                assert cells == [f"{n:,}" for row in table for n in row]
                for k in (0, 2):
                    page.locator("#gainDirection").select_option(str(k))
                    either = sum(table[k]) + sum(r[k] for r in table) - table[k][k]
                    assert f"{table[k][k]:,} of {either:,}" in page.locator("#gainJoint").inner_text()
                    stratified = study.get("duration_height")
                    assert page.locator("#gainGroups").is_visible() == bool(stratified)
                    if stratified:
                        check_gain_groups(page, stratified[width]["higher" if k else "lower"])
            assert "NaN" not in box.inner_text()
            expected = []
            for j, row in enumerate(study["means"] or []):
                for s, (a, b) in enumerate(study["times"][j]):
                    expected.extend(f"{x:,.2f}" for x in (b - a, *row["mpjpe_mm"][s], *row["root_xy_cm"][s]))
            assert page.locator("#gainMatched td").all_text_contents() == expected
            assert box.evaluate(
                "el=>Array.from(el.querySelectorAll('.grid')).every(g=>g.scrollWidth<=g.clientWidth+1)"
            )
        page.locator("#devSeed").select_option("1")
        assert not page.locator("#sharedGains").is_visible()
        page.locator("#devSeed").select_option("comparison")
        page.locator("#devProfile").select_option("dr")
        assert not page.locator("#sharedGains").is_visible()


def check_nominal_progress(page, root, group):
    for recipe in sorted({p["recipe"] for p in group.get("progress", [])}):
        studies = [p for p in group["progress"] if p["recipe"] == recipe]
        path = f"#dev/{group['scope']}/{recipe}/comparison/nominal/failed/gains"
        page.goto(root + path)
        page.locator("#gains[open]").wait_for()
        page.locator("#gains:focus").wait_for()
        assert page.locator("#devLinks a[href='" + path + "']").is_visible()
        for i, study in enumerate(studies):
            page.locator("#gainExperiment").select_option(str(i))
            check_late_history(page, study)
            source = page.locator("#gainSource")
            assert source.is_visible() == ("sources" in study)
            for name, population in {"all": study["all"], **study.get("sources", {})}.items():
                if source.is_visible():
                    source.select_option(name)
                n = population["common"]
                assert f"{n:,} of {population['clips']:,}" in page.locator("#gainScope").inner_text()
                assert page.locator("#gainRows tr").count() == len(study["seeds"]) * len(study["labels"])
                assert page.locator("#gains .grid").evaluate("el => el.scrollWidth <= el.clientWidth")
                if n:
                    counts = page.locator("#gainCounts").inner_text()
                    for key in ("always_better", "always_worse"):
                        assert f"{population[key]:,} (" in counts
                    assert page.locator("#gainBar i").count() == 3
                    assert "NaN" not in page.locator("#gains").inner_text()
                    size = page.locator("#gainThreshold")
                    assert size.is_visible() == ("minimum_mm" in population)
                    for k, pair in population.get("minimum_mm", {}).items():
                        size.select_option(k)
                        content = page.locator("#gainCounts").inner_text()
                        assert all(f"{v:,} (" in content for v in (*pair, n - sum(pair)))
        first = studies[0]
        page.locator("#devSeed").select_option(str(first["seeds"][0]))
        check_late_history(page, first, first["seeds"][0])
        assert page.locator("#gainRows tr").count() == len(first["labels"])
        if len(first["seeds"]) > 1:
            assert not page.locator("#gainThreshold").is_visible()
        assert (
            page.locator("#gainRows th").first.inner_text() == f"s{first['seeds'][0]} · {first['labels'][0]}"
        )
        page.locator("#devProfile").select_option("dr")
        assert not page.locator("#gains").is_visible()


def check_development_links(page, source, datasets):
    if not datasets:
        return
    root = source.as_uri()
    index = len(datasets) - 1
    dataset = datasets[index]
    run = dataset["runs"][-1]
    scope, recipe, seed = dataset["scope"], run["recipe"], str(run["seed"])
    selected = f"#dev/{scope}/{recipe}/{seed}/delay20/mpjpe_mm"
    page.goto("about:blank")
    page.goto(root + selected)
    link = page.locator("#devLink")
    link.wait_for()
    assert link.get_attribute("href") == selected
    assert page.locator("#devDataset").input_value() == str(index)
    assert page.locator("#devRecipe").input_value() == recipe
    assert page.locator("#devSeed").input_value() == seed
    assert page.locator("#devProfile").input_value() == "delay20"
    assert page.locator("#devMetric").input_value() == "mpjpe_mm"
    page.locator("#devProfile").select_option("dr")
    assert link.get_attribute("href") == selected.replace("/delay20/", "/dr/")
    page.goto(root + selected + "/%ZZ")
    page.locator("#viewError").wait_for()
    assert page.locator("#devProfile").input_value() == "dr"
    page.goto(root + selected)
    page.locator("#viewError").wait_for(state="hidden")
    assert page.locator("#devProfile").input_value() == "delay20"
    if run.get("coverage"):
        label = page.evaluate("row => title(row)", {"method": run["method"], "seed": run["seed"]})
        page.locator("#auditRun").select_option(label=label)
        page.locator("#auditLevel").select_option("99.99")
        step = page.locator("#auditStep")
        step.evaluate("e=>{e.value=e.max;e.oninput()}")
        audit = page.locator("#auditLink").get_attribute("href")
        assert audit == f"#coverage/{scope}/{recipe}/{run['method']}/{seed}/99.99/{run['saved']}"
        page.goto("about:blank")
        page.goto(root + audit)
        assert step.input_value() == str(run["saved"])
        assert page.locator("#auditRun").input_value() == label
        assert page.locator("#auditLevel").input_value() == "99.99"
        assert page.locator("#auditLink").get_attribute("href") == audit
        for suffix in ("0", str(run["saved"] + 1), "NaN", "1/2"):
            page.goto(root + audit.rsplit("/", 1)[0] + "/" + suffix)
            page.locator("#viewError").wait_for()
            assert step.input_value() == str(run["saved"])
    if any(g["scope"] == "full323k" and g.get("starts", {}).get("official") for g in datasets):
        url = "#dev/full323k/official/comparison/nominal/failed/starts"
        page.goto(root + url)
        page.locator("#starts[open]").wait_for()
        page.locator("#starts:focus").wait_for()
        page.keyboard.press("Tab")
        page.locator("#starts summary:focus").wait_for()
        assert page.locator("#devLinks a[href='" + url + "']").is_visible()
        page.locator("#starts summary").click()
        page.locator("#devLinks a[href='" + url + "']").click()
        page.locator("#starts[open]").wait_for()
        page.locator("#starts:focus").wait_for()
    for group in datasets:
        check_nominal_progress(page, root, group)
        check_shared_gains(page, root, group)
        first = next((r for r in group["runs"] if "sampling" in r), None)
        if first:
            url = f"#dev/{group['scope']}/{first['recipe']}/{first['seed']}/nominal/failed/sampling"
            page.goto(root + url)
            page.locator("#sampling[open]").wait_for()
            assert page.locator("#sampleDraw").input_value() == "512"
            assert page.locator("#devLinks a[href='" + url + "']").is_visible()
    page.goto("about:blank")
    page.goto(root)


def check(page, source, width):
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.on("request", lambda req: errors.append(req.url) if req.url.startswith("http") else None)
    page.set_default_timeout(4500)
    page.goto(source.as_uri())
    repeated_ids = page.locator("[id]").evaluate_all(
        "els => els.map(e => e.id).filter((id, i, ids) => ids.indexOf(id) !== i)"
    )
    assert not repeated_ids, repeated_ids
    payload = json.loads(page.locator("#mplay-data").text_content())
    # Direct entry should open the same three-seed comparison as the homepage.
    initial = next(
        (
            i
            for i, g in enumerate(payload["groups"])
            if (g["scope"], g["recipe"], g["cohort"]) == ("bones129k", "budget30", "comparison")
        ),
        0,
    )
    assert page.locator("#group").input_value() == str(initial)
    check_view_links(page, source, payload["groups"])
    check_development_links(page, source, payload.get("dev"))
    rows = page.locator("#body tr[data-key]")

    def layout():
        assert not errors, errors
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), width
        assert not page.locator("main").get_by_text("NaN", exact=True).count()

    def view(name):
        page.locator(f'[data-view="{name}"]').click()
        layout()

    def download(group, view_name):
        button = page.locator("#exportRows")
        if not rows.count():
            assert button.is_disabled()
            return
        assert button.is_enabled()
        if width not in (320, 1280):
            return
        with page.expect_download() as event:
            button.click()
        artifact = event.value
        assert group["scope"] in artifact.suggested_filename
        assert group["recipe"] in artifact.suggested_filename
        assert artifact.suggested_filename.endswith(".csv")
        with artifact.path().open(encoding="utf-8", newline="") as file:
            data = list(csv.DictReader(file))
        keys = rows.evaluate_all("els => els.map(el=>el.dataset.key)")
        policies = {r["run"]: r for r in group["fixed"]}
        for entry, key in zip(data, keys, strict=True):
            run, seconds = key.rsplit("@", 1)
            assert entry["run"] == run and entry["view"] == view_name
            assert entry["method"] == policies[run]["method"] and int(entry["seed"]) == policies[run]["seed"]
            assert all(entry[k] == group[k] for k in ("scope", "cohort", "protocol", "recipe"))
            assert "file" not in entry and "path" not in entry and None not in entry
            speed = next(r for r in group["speed"] if r["run"] == run)
            if view_name == "curve":
                assert int(entry["screen_clips"]) == 4096 and "failed" not in entry
                seen = next(r for r in speed["screen"] if r["seconds"] == float(seconds))
                assert float(entry["screen_mpjpe_mm"]) == seen["mpjpe_mm"]
                assert int(entry["screen_failed"]) == seen["failed"]
            elif view_name == "speed" and page.locator("#level").input_value() in ("custom", "quality"):
                target = page.locator("#level").input_value()
                assert entry["target_pct"] == "100" and entry["limits"] == target
                if target == "quality":
                    assert entry["status"] == speed["quality"]["status"]
                    for k, value in group["gates"].items():
                        assert float(entry["max_" + k]) == value
                else:
                    assert float(entry["max_mpjpe_mm"]) == 16
                    assert float(entry["max_dr_failed"]) == 40
                    assert "max_saturation" not in entry
            elif view_name == "speed":
                level = page.locator("#level").input_value()
                target = speed["milestones"].get(level, {})
                assert entry["target_pct"] == level and entry["status"] == target.get("status", "")
                assert "mpjpe_mm" not in entry and "seconds" not in entry
                for field in ("seconds", "observed_s"):
                    cell = entry[{"seconds": "certified_s", "observed_s": "observed_s"}[field]]
                    assert (float(cell) if cell else None) == target.get(field)
            else:
                assert float(entry["seconds"]) == float(seconds)
                pair = (run, float(seconds))
                frontier = {(r["run"], r["seconds"]): r for r in group["pareto"]}
                seen = frontier[pair] if view_name == "pareto" else policies[run]
                assert entry["on_frontier"] == str(pair in frontier).lower()
                assert int(entry["clips"]) == group["clips"]
                for field in ("failed", "mpjpe_mm", "p99_ms", "saturation", "dr_failed"):
                    assert (float(entry[field]) if entry[field] else None) == seen.get(field)

    def compare_frontier(group):
        keys = payload["frontier_metrics"]
        panel = page.locator("#frontierEvidence")
        front = group["pareto"]
        visited = set()
        for i, row in enumerate(group["fixed"]):

            def same(a, reference=row):
                return (a["run"], a["seconds"]) == (reference["run"], reference["seconds"])

            candidates = [p for p in front if not same(p)]
            dominators = [
                p
                for p in candidates
                if all(p[k] <= row[k] for k in keys) and any(p[k] < row[k] for k in keys)
            ]
            status = "failed" if row["failed"] else "frontier" if any(map(same, front)) else "dominated"
            if status in visited:
                continue
            visited.add(status)
            rows.nth(i).locator("button").click()
            assert panel.is_visible() and panel.get_attribute("data-status") == status
            panel.locator("summary").click()
            select = panel.locator("select")
            assert select.is_visible() == bool(candidates and not row["failed"])
            if select.is_visible():
                assert select.locator("option").count() == len(candidates)
                if dominators:
                    assert "dominates" in page.locator("#frontierReason").inner_text()
                for pos in {0, len(candidates) - 1}:
                    select.select_option(index=pos)
                    actual = panel.locator("tbody tr").evaluate_all(
                        "rows => rows.map(tr => [tr.dataset.key,tr.dataset.direction])"
                    )
                    name, seconds = select.input_value().rsplit("@", 1)
                    other = next(p for p in candidates if p["run"] == name and p["seconds"] == float(seconds))
                    assert len(actual) == 10 and [k for k, _ in actual[:7]] == keys
                    if width <= 705:
                        assert panel.locator(".grid").evaluate("el=>el.scrollWidth<=el.clientWidth")
                    for k, sign in actual:
                        expected = (
                            "missing"
                            if None in (row.get(k), other.get(k))
                            else (
                                "lower" if row[k] < other[k] else "higher" if row[k] > other[k] else "equal"
                            )
                        )
                        assert sign == expected, (sign, expected, k)
            layout()
            panel.locator("summary").click()

    def inspect_quality(group):
        level = page.locator("#level")
        dataset = next((d for d in payload.get("dev", []) if d["scope"] == group["scope"]), {})
        histories = {
            (r["method"], r["recipe"], r["seed"]): r["nominal_trace"]
            for r in dataset.get("runs", [])
            if r.get("matched_full") and r.get("nominal_trace")
        }
        declared = all("quality" in r for r in group["speed"])
        assert bool(page.locator('#level option[value="quality"]').count()) == declared
        if declared:
            level.select_option("quality")
            download(group, "speed")
            assert "Report limits" in page.locator("#inspect").inner_text()
            assert page.locator("#inspectAudit").count() == 0
            layout()
            by_name = {s["run"]: s["quality"]["checks"] for s in group["speed"]}
            for r in group["fixed"]:
                histories[r["method"], r["recipe"], r["seed"]] = by_name[r["run"]]
        if not all((r["method"], r["recipe"], r["seed"]) in histories for r in group["fixed"]):
            return
        level.select_option("custom")
        assert page.locator("#qualityLimits").is_visible()
        assert rows.count() == 0 and page.locator("#exportRows").is_disabled()
        page.locator('[data-target="mpjpe_mm"]').fill("16")
        failures = page.locator('[data-target="dr_failed"]')
        failures.fill("0.5")
        assert rows.count() == 0 and page.locator("#qualityError").is_visible()
        failures.fill("40")
        assert not page.locator("#qualityError").is_visible()
        assert rows.count() == len(group["fixed"])
        download(group, "speed")
        for i, r in enumerate(group["fixed"]):
            key = r["method"], r["recipe"], r["seed"]
            checks = histories[key]
            known = {p["seconds"]: p for p in group["fixed"] + group["pareto"] if p["run"] == r["run"]}
            passed = pending = None
            for c in checks:
                if c["failure_floor"]:
                    continue
                when = c["seconds"]
                available = known.get(when) or c.get("metrics")
                measured = available or c.get("nominal_metrics", {})
                if measured.get("mpjpe_mm", 0) > 16 or measured.get("dr_failed", 0) > 40:
                    continue
                if available and {"mpjpe_mm", "dr_failed"}.issubset(available):
                    passed = when
                    break
                pending = pending or when
            expected = "Unresolved" if pending else "Certified" if passed else "Not reached"
            fields = rows.nth(i).locator("td").all_inner_texts()
            assert fields[2] == expected, (r["run"], fields, pending, passed)
            assert fields[0] == (f"{passed:,.2f}" if passed and not pending else "—")
            assert fields[1] == (f"{passed:,.2f}" if passed else "—")
            assert fields[3] == (f"{pending:,.2f}" if pending else "—")
        assert "Exploratory" in page.locator("#inspect").inner_text()
        assert page.locator("#inspectAudit").count() == 0
        layout()
        level.select_option("100")
        assert not page.locator("#qualityLimits").is_visible()

    def inspect_coverage(group):
        """The speedrun must open its own threshold, policy and earliest undecided save."""
        visits = set()
        link = page.locator("#inspectAudit")
        dataset = next((d for d in payload.get("dev", []) if d["scope"] == group["scope"]), None)
        for level in ("100", "99.99"):
            if not page.locator(f'#level option[value="{level}"]').count():
                continue
            page.locator("#level").select_option(level)
            for i, row in enumerate(group["fixed"]):
                run = next(
                    (
                        r
                        for r in (dataset or {}).get("runs", [])
                        if r.get("matched_full") and all(r[k] == row[k] for k in ("method", "recipe", "seed"))
                    ),
                    {},
                )
                mark = run.get("coverage", {}).get(level)
                ranked = next(r for r in group["speed"] if r["run"] == row["run"])["milestones"].get(level)
                match = (
                    mark and ranked and all(mark[k] == ranked[k] for k in ("status", "seconds", "observed_s"))
                )
                state = (level, mark["status"] if match else None)
                change = group.get("conditions", {}).get("after_coverage", {}).get(row["run"])
                if state in visits and not change:
                    continue
                visits.add(state)
                rows.nth(i).locator("button").click()
                assert link.is_visible() == bool(match), (row["run"], state)
                area = page.locator("#afterCoverage")
                assert area.is_visible() == bool(change and level == "100")
                if area.is_visible():
                    content = area.inner_text()
                    assert f"{change['common']:,} shared successes" in content
                    assert f"{change['lost']:,} under nominal control" in content
                    if change["common"]:
                        assert f"{change['better']:,} lower" in content
                        assert f"{change['worse']:,} higher" in content
                        assert area.locator(".strip i").count() == 3
                    layout()
                if not match:
                    continue
                focus = mark["next_save_s"] or mark["seconds"] or row["seconds"]
                pos = next(j for j, s in enumerate(run["nominal_trace"], 1) if s["seconds"] == focus)
                if mark["next_save_s"]:
                    assert f"{focus:,.2f} s" in page.locator("#inspect").inner_text()
                link.click()
                assert page.locator("#devRecipe").input_value() == row["recipe"]
                assert page.locator("#devSeed").input_value() == str(row["seed"])
                assert page.locator("#devProfile").input_value() == "nominal"
                assert page.locator("#auditLevel").input_value() == level
                assert page.locator("#auditRun").input_value() == rows.nth(i).locator("button").inner_text()
                assert page.locator("#auditStep").input_value() == str(pos)
                assert page.locator("#auditCaption").inner_text().startswith(f"Save {pos} of ")
                layout()

    for index, group in enumerate(payload["groups"]):
        page.locator("#group").select_option(index=index)
        policies = group["fixed"]
        assert rows.count() == len(policies)
        compare_frontier(group)
        pair = next(((i, r["recipe_pair"]) for i, r in enumerate(policies) if "recipe_pair" in r), None)
        if pair:
            pos, comparison = pair
            rows.nth(pos).locator("button").click()
            for name, change in comparison["profiles"].items():
                page.locator("#recipeCondition").select_option(name)
                info = page.locator("#recipeChange").inner_text()
                assert f"{change['lost']:,} lost" in info and f"{change['recovered']:,} recovered" in info
                assert f"{change['common']:,} shared" in info
                if change["common"]:
                    assert f"{change['better']:,} lower" in info and f"{change['worse']:,} higher" in info
                    assert "P95" in info
                layout()
        else:
            assert page.locator("#recipeChange").count() == 0
        subjects = set()
        for pos, row in enumerate(policies):
            data = row.get("recipe_pair", {}).get("consistency")
            if not data or row["method"] in subjects:
                continue
            subjects.add(row["method"])
            rows.nth(pos).locator("button").click()
            panel = page.locator("#recipeConsistency")
            panel.locator("summary").click()
            for profile, item in data.items():
                page.locator("#recipeCondition").select_option(profile)
                assert panel.evaluate("el => el.open")
                content = panel.inner_text()
                assert f"{item['common']:,} motions completed by all six" in content
                assert f"{item['lost_any']:,} lost" in content
                assert f"{item['recovered_any']:,} recovered" in content
                assert f"{item['reversed']:,} switched" in content
                if item["common"]:
                    assert f"{item['better_all']:,} lower in every seed" in content
                    assert f"{item['worse_all']:,} higher in every seed" in content
                    assert f"{item['mixed']:,} changed direction" in content
                    for mm, (low, high) in item["minimum_mm"].items():
                        assert f"≥ {mm} mm · {low:,} lower · {high:,} higher" in content
                    selector = page.locator("#recipeGroup")
                    assert selector.is_visible() == ("groups" in item)
                    for key, cells in item.get("groups", {}).items():
                        selector.select_option(key)
                        lines = page.locator("#recipeGroupRows .groupMetric").all_inner_texts()
                        assert len(lines) == 4
                        for text, (clips, shared, better, worse) in zip(lines, cells, strict=True):
                            assert f"{shared:,} / {clips:,} shared" in text
                            if shared:
                                assert f"{better:,} lower" in text and f"{worse:,} higher" in text
                            else:
                                assert "%" not in text
                        layout()
                    picker = page.locator("#drawSelect")
                    assert picker.is_visible() == ("draws" in item)
                    if "draws" in item:
                        study = item["draws"]
                        for key in ("1", "2", "3", "0", "all"):
                            picker.select_option(key)
                            text = page.locator("#drawResults").inner_text()
                            for i, label in enumerate(("Cases", "Controls")):
                                g = study[label.lower()]
                                if key == "all":
                                    count = g["certain"]
                                    assert "percentage points" in text
                                elif key == "0":
                                    count = study["repeat"]["classifications"][i][0]
                                    assert "matched exactly" in text
                                else:
                                    count = g["per_draw"][int(key) - 1]["Y"]
                                assert f"{label} · {count:,} of {study['pairs']:,} positive" in text
                            layout()
                layout()
        for pos, row in enumerate(policies):
            if "library_pair" not in row:
                continue
            rows.nth(pos).locator("button").click()
            comparison = row["library_pair"]
            page.locator("#libraryComparison summary").click()
            detail = page.locator("#libraryComparison").inner_text()
            assert ("Training code also differs" in detail) == comparison["different_code"]
            for name, change in comparison["profiles"].items():
                page.locator("#libraryCondition").select_option(name)
                info = page.locator("#libraryChange").inner_text()
                excluded = comparison["clips"] - change["common"]
                assert f"{excluded - change['lost']:,} → {excluded - change['recovered']:,} failures" in info
                assert f"{change['common']:,} shared" in info
                for block in comparison["by_subset"][name].values():
                    assert f"{block['clips']:,} clips" in info and f"{block['failed']:,} failed" in info
                assert page.locator("#libraryCohort").is_visible() == ("cohort" in comparison)
                if "cohort" in comparison:
                    cohort = comparison["cohort"][name]
                    assert f"{cohort['common']:,} completed by all six" in info
                    assert f"{cohort['lost_any']:,} motions lost" in info
                    for totals in cohort["sources"].values():
                        assert (
                            f"{totals['any']:,} failed in any seed · {totals['all']:,} in all three" in info
                        )
                    if cohort["common"]:
                        assert f"Full-323K training · {cohort['directions'][2][2]:,}" in info
                layout()
            break
        for pos, row in enumerate(policies):
            if "recipe_mismatch" in row:
                rows.nth(pos).locator("button").click()
                assert page.locator("#recipeChange").count() == 0
                reason = page.locator("#inspect .recipeMismatch").inner_text()
                assert all(label in reason for label in row["recipe_mismatch"])
                layout()
                break
        page.locator("#limits summary").click()
        match_all = page.locator("#allSeeds")
        formal = group["cohort"] == "comparison"
        assert match_all.is_visible() == formal
        if formal:
            table = page.locator("#seedLimits tbody")
            nominal = page.locator('[data-limit="failed"]')
            matches = {}
            for row in policies:
                matches.setdefault(row["method"], {})[row["seed"]] = row
            match_all.check()
            assert rows.count() == 3 * sum(len(d) == 3 for d in matches.values())
            assert table.inner_text().count("Missing save") == 3 * len(matches) - len(policies)
            nominal.fill("0")
            stable = [d for d in matches.values() if len(d) == 3 and not any(r["failed"] for r in d.values())]
            assert rows.count() == 3 * len(stable)
            assert table.inner_text().count("Nominal failures") == sum(r["failed"] > 0 for r in policies)
            page.locator("#seed").select_option(index=1)
            assert rows.count() == len(stable)
            page.locator("#seed").select_option("all")
            nominal.fill("")
            page.locator("#covered").check()
            assert rows.count() == 3 * len(stable)
            page.locator("#covered").uncheck()
            view("pareto")
            assert not match_all.is_visible() and rows.count() == len(group["pareto"])
            view("trade")
            assert match_all.is_checked()
            match_all.uncheck()
            assert rows.count() == len(policies)
        budget = page.locator('[data-limit="seconds"]')
        budget.fill("0")
        assert rows.count() == 0 and "No matching" in page.locator("#inspect").inner_text()
        download(group, "trade")
        assert page.locator("#frontierEvidence").is_hidden()
        assert page.locator("#recipeChange").count() == 0
        cutoff = min(p["seconds"] for p in policies)
        budget.fill(str(cutoff))
        keep = [p for p in policies if p["seconds"] <= cutoff]
        assert rows.count() == len(keep)
        view("robust")
        assert rows.count() == len(keep)
        download(group, "robust")
        detail = group.get("conditions")
        panel = page.locator("#conditions")
        assert panel.is_visible() == bool(detail)
        if detail:
            for condition in ("dr", "delay20"):
                page.locator("#condition").select_option(condition)
                changes = [detail["runs"][r["run"]][condition] for r in keep]
                bars = page.locator("#conditionBars strong").all_text_contents()
                assert sorted(bars) == sorted(f"{v['lost']:,} / {v['recovered']:,}" for v in changes)
                assert page.locator("#conditionRows tr").count() == len(keep)
                if detail["common"]:
                    assert f"{detail['common']:,}" in page.locator("#conditionSummary").inner_text()
                layout()
            check_stress(page, detail, keep, layout)
            repeat = page.locator("#seedRepeat")
            studies = detail.get("repeatability", {})
            shown = [s for m, s in studies.items() if any(r["method"] == m for r in keep)]
            assert repeat.is_visible() == bool(shown)
            if shown:
                for condition in ("dr", "delay20", "nominal"):
                    page.locator("#repeatProfile").select_option(condition)
                    series = repeat.locator("tbody tr")
                    assert series.count() == len(shown)
                    for i, study in enumerate(shown):
                        metrics = study["profiles"][condition]
                        bins = metrics["failure_patterns"]
                        counts = [
                            sum(x for k, x in enumerate(bins) if k.bit_count() == n) for n in (1, 2, 3, 0)
                        ]
                        cells = series.nth(i).locator("td").all_text_contents()
                        assert cells[:4] == [f"{x:,}" for x in counts]
                        assert (cells[4] == "—") == (not bins[0])
                    layout()
            methods = {r["method"] for r in keep}
            access = group.get("nabla_access")
            order = page.locator("#nablaOrder")
            assert order.is_visible() == bool(access and "nablamimic" in methods)
            pose = group.get("pose_tail")
            assert page.locator("#poseTail").is_visible() == bool(pose and set(pose["methods"]) <= methods)
            assert page.locator("#poseTarget").is_visible() == bool(
                group.get("pose_target") and set(pose["methods"]) <= methods
            )
            pairs = [q for q in detail.get("method_pairs", []) if set(q["methods"]) <= methods]
            assert page.locator("#methodPairBlock").is_visible() == bool(pairs)
            budget.fill("")
            check_stress(page, detail, policies, layout)
            check_pose_tail(page, pose, layout)
            check_pose_target(page, group, layout)
            assert order.is_visible() == bool(access)
            if access:
                for condition in ("dr", "delay20", "nominal"):
                    page.locator("#repeatProfile").select_option(condition)
                    summary = order.locator("#orderRows tr")
                    assert summary.count() == 3
                    for i, entry in enumerate(access["profiles"][condition]):
                        order.locator("#orderPair").select_option(str(i))
                        cells = summary.nth(i).locator("td").all_text_contents()
                        assert cells[0] == f"{entry['directions'][0]['count']:,}"
                        for cell, key in zip(
                            cells[1:], ("failure_pp", "mpjpe_mm", "root_xy_cm"), strict=True
                        ):
                            value = entry["balanced"][key]
                            if value is None:
                                assert cell == "—"
                            else:
                                assert abs(float(cell.replace(",", "")) - value) < 0.000501
                        cards = order.locator("#orderDetail article")
                        assert cards.count() == 2
                        for j, d in enumerate(entry["directions"]):
                            body = cards.nth(j).inner_text()
                            assert f"{d['failed'][0]:,} vs {d['failed'][1]:,} failures" in body
                            assert f"{d['common']:,} shared" in body
                    layout()
            pairs = detail.get("method_pairs", [])
            assert page.locator("#methodPairBlock").is_visible() == bool(pairs)
            if pairs:
                select = page.locator("#methodPair")
                assert select.locator("option").count() == len(pairs)
                for i, pair in enumerate(pairs):
                    select.select_option(index=i)
                    checks = group.get("pair_checks", [])
                    assert page.locator("#pairChecks").is_visible() == bool(checks)
                    if checks:
                        menu = page.locator("#pairCandidate")
                        for direction, outcome in enumerate(checks[i]):
                            menu.select_option(str(direction))
                            verdict = page.locator("#pairVerdict")
                            assert verdict.get_attribute("data-eligible") == str(outcome["eligible"]).lower()
                            expected_seed_failures = [f"{s['failed']:,}" for s in outcome["seeds"]]
                            assert (
                                page.locator("#pairTrials .failures").all_text_contents()
                                == expected_seed_failures
                            )
                            for s, iteration in enumerate(outcome["seeds"]):
                                trial = page.locator("#pairTrials tr").nth(s)
                                for key in ("improved", "regressions"):
                                    assert trial.locator("." + key).get_attribute("data-items") == ",".join(
                                        iteration[key]
                                    )
                            layout()
                    for profile in ("dr", "delay20", "nominal"):
                        page.locator("#pairProfile").select_option(profile)
                        row = pair["profiles"][profile]
                        count = row["failures"][0][0]
                        assert f"{count:,}" in page.locator("#pairCohort").inner_text()
                        grid = page.locator("#pairDirections td strong").all_text_contents()
                        assert grid == [f"{v:,}" for line in row["directions"] for v in line]
                        means = page.locator("#pairMeans td").all_inner_texts()
                        expected = [
                            row[key][side][s] if count else None
                            for s in range(3)
                            for key in ("mpjpe_mm", "root_xy_cm")
                            for side in (0, 1)
                        ]
                        assert len(means) == 12
                        for value, shown_value in zip(expected, means, strict=True):
                            if value is None:
                                assert shown_value == "—"
                            else:
                                assert abs(value - float(shown_value.replace(",", ""))) <= 0.00501
                        layout()
            budget.fill(str(cutoff))
        cap_dr = page.locator('[data-limit="dr_failed"]')
        cap_dr.fill("0.5")
        assert page.locator("#limitError").is_visible() and rows.count() == 0
        assert panel.is_hidden()
        cap_dr.fill("0")
        assert rows.count() == sum(p["dr_failed"] == 0 for p in keep)
        assert page.locator("#limitError").is_hidden()
        cap_dr.fill("")
        budget.fill("-5")
        assert page.locator("#limitError").is_visible() and rows.count() == 0
        budget.fill("")
        for key in ("mpjpe_mm", "root_xy_cm", "p99_ms", "failed", "dr_failed", "delay20_failed"):
            control = page.locator(f'[data-limit="{key}"]')
            values = [p[key] for p in policies if p.get(key) is not None]
            cap = min(values, default=0)
            control.fill(str(cap))
            assert rows.count() == values.count(cap), (
                key,
                cap,
                values,
                control.input_value(),
                control.evaluate("el => el.valueAsNumber"),
                page.locator("#body").inner_text(),
            )
            layout()
            control.fill("")
        if detail and detail.get("earlier"):
            view("pareto")
            assert rows.count() == len(group["pareto"])
            for change in detail["earlier"]:
                pos = next(
                    i
                    for i, r in enumerate(group["pareto"])
                    if (r["run"], r["seconds"]) == (change["run"], change["seconds"])
                )
                rows.nth(pos).locator("button").click()
                for name, item in change["profiles"].items():
                    page.locator("#saveCondition").select_option(name)
                    info = page.locator("#saveChange").inner_text()
                    assert f"{item['lost']:,} lost" in info and f"{item['recovered']:,} recovered" in info
                    assert f"{item['common']:,} shared" in info
                    layout()
                target = next(
                    (
                        p
                        for c in payload.get("curves", [])
                        for r in c["runs"]
                        for p in r["points"]
                        if p.get("matched_full", {}).get("earlier") and p["checkpoint_s"] == change["seconds"]
                    ),
                    None,
                )
                if target:
                    page.locator("#inspectHistory").click()
                    assert page.locator("#historyProfile").input_value() == name
                    total = target["matched_full"]
                    summary = page.locator("#historyFull").inner_text()
                    assert f"{total[name]['failed']:,} / {total['count']:,}" in summary
                    assert "Earlier" in summary
                    layout()
            view("trade")
            assert page.locator("#saveChange").count() == 0
        latency = page.locator('[data-limit="p99_ms"]')
        latency.fill("1000")
        view("pareto")
        assert panel.is_hidden()
        download(group, "pareto")
        assert rows.count() == sum(
            r.get("p99_ms") is not None and r["p99_ms"] <= 1000 for r in group["pareto"]
        )
        view("speed")
        assert page.locator("#limits").is_hidden() and rows.count() == len(policies)
        inspect_coverage(group)
        download(group, "speed")
        inspect_quality(group)
        view("curve")
        assert page.locator("#limits").is_hidden()
        download(group, "curve")
        view("trade")
        assert latency.input_value() == "1000"
        page.locator("#reset").click()
        assert latency.input_value() == "" and rows.count() == len(policies)
        assert not match_all.is_checked()
        assert not page.locator("#limits").evaluate("el => el.open")
        page.locator("#head button").nth(1).click()
        download(group, "trade")
        layout()

    reservation = payload.get("reservation")
    assert page.locator("#reservation").is_visible() == bool(reservation)
    if reservation:
        assert page.locator("#computeJump").is_visible()
        assert page.locator("#hostNote").is_visible() == ("host" in reservation)
        assert page.locator("#deviceRows tr").count() == 1 + reservation["devices"]
        slots = page.locator("#deviceSlot")
        assert page.locator("#deviceSlot option").count() == 1 + reservation["devices"]
        for i, row in enumerate(reservation["overall"]["training"]["slots"]):
            slots.select_option(str(i))
            summary = page.locator("#deviceSummary").inner_text()
            assert f"{row['covered_pct']:.1f}%" in summary
            assert page.locator("#deviceRows [data-selected=true] button").inner_text() == f"Slot {i + 1}"
        page.locator("#deviceRows button").first.click()
        assert slots.input_value() == "all"
        for metric in ("busy_pct", "resident_pct", "utilization_pct"):
            page.locator("#deviceMetric").select_option(metric)
            assert page.locator("#deviceChart path").get_attribute("d")
            for key, w in [("Home", reservation["windows"][0]), ("End", reservation["windows"][-1])]:
                page.locator("#deviceProbe").press(key)
                value = page.locator("#deviceValue").inner_text()
                assert f"{w['start_s'] / 3600:.2f}–{w['end_s'] / 3600:.2f} h" in value
                assert f"{w['fleet']['missing_s']:,} missing" in value
            layout()
    cpu = payload.get("cpu_profiles", [])
    assert page.locator("#cpuProfile").is_visible() == bool(cpu)
    if cpu:
        assert page.locator("#computeJump").is_visible()
        assert page.locator("#cpuRows tr").count() == len(cpu)
        assert page.locator("#cpuBars .measure div").count() == 5 * len(cpu)
        for index, phase in enumerate(("integrate", "predict", "control")):
            page.locator("#cpuComponent").select_option(index=index)
            for factor in (1, 2, 4):
                page.locator("#cpuFactor").select_option(str(factor))
                shares = [v["shares"][phase] for v in cpu]
                assert page.locator("#cpuBars strong").all_text_contents() == [
                    f"{1 / (1 - s + s / factor):.2f}×" for s in shares
                ]
            layout()
    hour = payload.get("long_study")
    assert page.locator("#longStudy").is_visible() == bool(hour)
    assert page.locator("#longJump").is_visible() == bool(hour)
    for method, data in (hour or {}).items():
        page.locator("#longMethod").select_option(method)
        assert page.locator("#longSeed option").count() == len(data["seeds"])
        for profile, result in data["profiles"].items():
            page.locator("#longProfile").select_option(profile)
            assert page.locator("#longRows tr").count() == len(result["pairs"])
            for pair in result["pairs"]:
                seed = str(pair["seed"])
                page.locator("#longSeed").select_option(seed)
                summary = page.locator("#longSummary").inner_text()
                assert f"Seed {seed}" in summary and f"{pair['common']} shared" in summary
                assert page.locator('#longRows [aria-current="true"] th').inner_text() == "Seed " + seed
                assert page.locator("#longBars .measure").count() == (2 if pair["common"] else 0)
                for i, dataset in enumerate(("bones129k", "full323k")):
                    bar = page.locator("#longBars .bar").nth(i).inner_text()
                    assert f"{pair[dataset]['updates']:,} updates" in bar
                    assert f"{pair[dataset]['failed']} of 296 failed" in bar
                history = pair.get("history")
                clocks = data.get("clocks", {}).get(seed)
                assert page.locator("#longClock").is_visible() == bool(clocks)
                if clocks:
                    assert page.locator("#examRails .measure").count() == 2
                    for i, key in enumerate(("bones129k", "full323k")):
                        rail = page.locator("#examRails .measure").nth(i)
                        assert rail.locator(".exam").count() == clocks[key]["exams"]
                        assert rail.locator("i").count() == len(clocks[key]["timeline"])
                        values = page.locator("#examValues tr").nth(i).locator("td")
                        assert values.nth(3).inner_text() == f"{clocks[key]['exam_s']:,.1f} s"
                assert page.locator("#longHistory").is_visible() == bool(history)
                if history:
                    page.locator("#longPopulation").select_option("seed")
                    plot = page.locator("#longPlot")
                    cells = page.locator("#longValues tr")
                    assert cells.count() == 4
                    for metric in ("mpjpe", "drift", "failed"):
                        page.locator("#longMetric").select_option(metric)
                        show = metric == "failed" or history["clips"] > 0
                        assert plot.is_visible() == show
                        if show:
                            assert plot.locator("polyline").count() == 2
                            assert "NaN" not in plot.inner_html()
                        row = cells.first.locator("td").all_text_contents()
                        p = history["points"][0]["bones129k"]
                        assert row[2] == f"{p['seconds']:,.2f} s"
                        assert row[4] == ("—" if p["updates"] is None else f"{p['updates']:,}")
                        if metric == "failed":
                            assert row[0] == str(p["failed"])
                    if "history" in result:
                        page.locator("#longPopulation").select_option("all")
                        assert page.locator('#longMetric option[value="failed"]').count() == 0
                        page.locator("#longMetric").select_option("drift")
                        assert ("±" in cells.first.inner_text()) == bool(result["history"]["clips"])
                layout()
            assert ("of 3 seeds" in page.locator("#longNote").inner_text()) == (len(data["seeds"]) < 3)

    rotation = payload.get("fast_study")
    assert page.locator("#rotation").is_visible() == bool(rotation)
    if rotation:
        seeds = rotation["seeds"]
        for profile, result in rotation["profiles"].items():
            page.locator("#rotationProfile").select_option(profile)
            assert page.locator("#rotationRows tr").count() == len(seeds)
            for pair in result["pairs"]:
                seed = str(pair["seed"])
                page.locator("#rotationSeed").select_option(seed)
                summary = page.locator("#rotationSummary").inner_text()
                assert f"Seed {seed}" in summary and f"{pair['common']} shared" in summary
                active = page.locator('#rotationRows [aria-current="true"] th')
                assert active.inner_text() == "Seed " + seed
                assert page.locator("#rotationBars i").count() == sum(
                    pair[k]["all_s"] is not None for k in ("bones129k", "full323k")
                )
                assert not any(
                    s in page.locator("#rotation").inner_text() for s in ("NaN", "undefined", "Infinity")
                )
                layout()
            assert ("of 3 seeds" in page.locator("#rotationNote").inner_text()) == (len(seeds) < 3)

    for pick, area in (
        ("scaleGroup", "scaling"),
        ("heldGroup", "held"),
        ("devDataset", "dev"),
        ("studyGroup", "studies"),
        ("morphGroup", "morph"),
    ):
        selector = page.locator("#" + pick)
        if selector.is_visible():
            for i in range(selector.locator("option").count()):
                selector.select_option(index=i)
                if pick == "scaleGroup":
                    item = payload["scaling"][i]
                    source_panel = page.locator("#scaleSources")
                    recipes = page.locator("#scaleRecipes")
                    assert source_panel.is_visible() == ("sources" in item)
                    assert recipes.is_visible() == ("recipes" in item)
                    if "sources" in item:
                        if not source_panel.evaluate("e => e.open"):
                            source_panel.locator("summary").click()
                        for metric in ("mpjpe_mm", "root_xy_cm"):
                            page.locator("#scaleError").select_option(metric)
                            scope = list(item["sources"])[i % 3]
                            page.locator("#scaleSubset").select_option(scope)
                            row = item["sources"][scope]
                            assert (
                                f"{row['shared_sources']} of {row['total_sources']}"
                                in page.locator("#sourceSummary").inner_text()
                            )
                            if effect := row[metric]:
                                share = page.locator("#sourceShare").inner_text()
                                assert f"Lower {effect['improved']}" in share
                                assert f"Higher {effect['worsened']}" in share
                                assert (
                                    f"{effect['mean_delta']:+.3f}"
                                    in page.locator("#sourceEffect").inner_text()
                                )
                        layout()
                    if "recipes" in item:
                        if not recipes.evaluate("e => e.open"):
                            recipes.locator("summary").click()
                        comparison = item["recipes"]
                        assert f"{comparison['shared']} common" in page.locator("#recipeNote").inner_text()
                        assert page.locator("#recipeRows tr").count() == 3
                        assert page.locator("#recipeRows tr").first.locator("td").first.inner_text() == (
                            f"{comparison['rows'][0]['seconds'][0]:,.2f}"
                        )
                if pick == "morphGroup":
                    study = payload["paired"]["trials"][i]
                    for metric in ("fell", "numerical_stops", "step_fraction"):
                        page.locator("#morphMetric").select_option(metric)
                        assert page.locator("#morphBars .measure").count() == 6
                        layout()
                    for j, row in enumerate(study["rows"]):
                        stops = [row[p]["numerical_stops"] for p in ("native", "g1_duration")]
                        assert page.locator("#morphRows tr").nth(j).locator("td").last.inner_text() == (
                            f"{stops[0]} / {stops[1]}"
                        )
                    data = study.get("outcomes")
                    assert page.locator("#morphOverlap").is_visible() == bool(data)
                    repeat = study.get("repeats")
                    assert page.locator("#morphRepeat").is_visible() == bool(repeat)
                    if data:
                        for mode in ("changed", "incomplete", "all"):
                            page.locator("#morphSubset").select_option(mode)
                            patterns = {
                                flags: count
                                for flags, count in data["joint"].items()
                                if (mode != "changed" or flags[1:3] != flags[3:])
                                and (mode != "incomplete" or flags != "11111")
                            }
                            counts = page.locator("#morphPatternRows th").all_text_contents()
                            assert list(map(int, counts)) == sorted(patterns.values(), reverse=True)
                            assert page.locator("#morphPatternRows td .good").count() == sum(
                                key.count("1") for key in patterns
                            )
                            assert (
                                page.locator("#morphCount")
                                .inner_text()
                                .startswith(f"{sum(patterns.values())} of ")
                            )
                            layout()
                        for profile in ("native", "g1_duration"):
                            page.locator("#morphDuration").select_option(profile)
                            counts = page.locator("#morphBreakdown strong").all_text_contents()
                            assert len(counts) == 8
                            assert sum(map(int, counts)) == payload["paired"]["heldout"]
                            assert int(counts[0]) == data[profile].get("111", 0)
                            if repeat:
                                values = repeat[profile]
                                assert (
                                    f"{values['all']} intervals"
                                    in page.locator("#morphRepeatSummary").inner_text()
                                )
                                numbers = page.locator("#morphRepeatRows td").all_text_contents()
                                assert list(map(int, numbers)) == [
                                    n for robot in ("g1", "h2", "a3") for n in values[robot]
                                ]
                            layout()
                if pick == "heldGroup":
                    panel = payload["cohorts"][i]
                    measure = page.locator("#heldMetric")
                    for mode in ("joint", "shared_mpjpe_mm", "shared_root_xy_cm"):
                        measure.select_option(mode)
                        count = len(panel["profiles"][0]["rows"])
                        assert page.locator("#heldBars .devBar").count() == count * (
                            3 if mode == "joint" else 1
                        )
                    measure.select_option("joint")
                    for index, profile in enumerate(panel["profiles"]):
                        page.locator("#heldProfile").select_option(index=index)
                        assert page.locator("#heldNote").inner_text().startswith(f"{profile['shared']} of ")
                        match = profile.get("nabla_recipes")
                        assert page.locator("#heldNabla").is_visible() == bool(match)
                        if match:
                            summary = page.locator("#heldNablaSummary").inner_text()
                            assert summary.startswith(f"{match['shared']} motions")
                            assert "888 attempts" in summary
                            assert page.locator("#heldNablaRows tr").count() == 3
                            for j, point in enumerate(match["rows"]):
                                cells = page.locator("#heldNablaRows tr").nth(j).locator("td")
                                assert cells.nth(2).inner_text() == " → ".join(map(str, point["failed"]))
                                assert list(map(int, cells.all_text_contents()[3:5])) == [
                                    point["lost"],
                                    point["recovered"],
                                ]
                    page.locator("#heldSeed").select_option("1")
                    assert "±" not in page.locator("#heldRows").inner_text()
                    if panel["profiles"][-1].get("nabla_recipes"):
                        assert page.locator("#heldNablaRows tr").count() == 1
                        assert "296 attempts" in page.locator("#heldNablaSummary").inner_text()
                    page.locator("#heldSeed").select_option("all")
                if pick == "studyGroup":
                    page.locator("#studyMetric").select_option("p95_mpjpe_mm")
                    index = int(page.locator("#studyCase").input_value())
                    if payload["studies"][index].get("devices"):
                        assert "Each pair shares one H100" in page.locator("#studyQuestion").inner_text()
                    if "same_cache_start" in payload["studies"][index]:
                        word = "matched" if payload["studies"][index]["same_cache_start"] else "differed"
                        assert (
                            f"Initial compiler caches {word}" in page.locator("#studyQuestion").inner_text()
                        )
                    profile = page.locator("#studyProfile").input_value()
                    repeats = [
                        point["reproduction"]
                        for point in payload["studies"][index]["points"]
                        if "reproduction" in point
                    ]
                    second = page.locator("#secondDevice")
                    assert second.is_visible() == bool(repeats)
                    if repeats:
                        second.locator("summary").click()
                        shown = second.locator("tbody tr")
                        assert shown.count() == len(repeats)
                        for condition in ("nominal", "delay20", "dr"):
                            page.locator("#studyProfile").select_option(condition)
                            for j, repeat in enumerate(repeats):
                                cells = shown.nth(j).locator("td").all_text_contents()
                                p = repeat["profiles"][condition]
                                assert cells[0] == f"{p['changed_rows']} / 512"
                                assert cells[1] == f"{repeat['changed_tensors']} / {repeat['tensor_count']}"
                                assert cells[2] == ("Identical" if repeat["same_policy"] else "Different")
                                assert cells[3] == ("Identical" if repeat["same_archive"] else "Different")
                        page.locator("#studyProfile").select_option(profile)
                        second.locator("summary").click()
                    expected = payload["studies"][index]["profiles"][profile]["rows"]
                    changes = payload["studies"][index]["profiles"][profile].get("mpjpe_change_mm")
                    assert page.locator("#studyMotion").is_visible() == bool(changes)
                    if changes:
                        legend = page.locator("#studyShare").inner_text()
                        assert f"Lower {changes['improved']}" in legend
                        assert f"Higher {changes['worsened']}" in legend
                        page.locator("#studyProfile").select_option("delay20")
                        info = payload["studies"][index]["profiles"]["delay20"]
                        penalty = info.get("excess_mpjpe_mm") if info.get("mpjpe_change_mm") else None
                        note = page.locator("#studyPenalty")
                        assert note.is_visible() == bool(penalty)
                        if penalty:
                            assert f"{penalty['common_success']} motions" in note.inner_text()
                            assert f"{penalty['delta']:.3f} mm" in note.inner_text()
                        page.locator("#studyProfile").select_option(profile)
                        if profile == "nominal":
                            assert not note.is_visible()
                    for j, row in enumerate(expected):
                        x = row.get("p95_mpjpe_mm")
                        value = "—" if x is None else f"{x:,.2f}"
                        assert page.locator("#studyRows tr").nth(j).locator("td").nth(4).inner_text() == value
                        bar = page.locator("#studyBars .bar").nth(j)
                        assert bar.inner_text().endswith(value if x is None else value + " mm")
                    tag = payload["studies"][index].get("repeat")
                    assert page.locator("#repeats").is_visible() == bool(tag)
                    if tag:
                        measure = page.locator("#studyMetric")
                        measure.select_option("failed")
                        peers = sorted(
                            (r for r in payload["studies"] if r.get("repeat") == tag),
                            key=lambda r: r["seed"],
                        )
                        assert [p["seed"] for p in peers] == [1, 2, 3]
                        deltas = []
                        for row in peers:
                            a, b = row["profiles"][profile]["rows"]
                            deltas.append(b["failed"] - a["failed"])
                        changes = page.locator("#repeatRows tr td:nth-child(5)").all_text_contents()
                        assert changes == [f"{d:+d}" if d else "0" for d in deltas]
                        middle = sorted(changes, key=int)[1]
                        assert f"Median change {middle} " in page.locator("#repeatSummary").inner_text()
                        page.locator("#repeatRows button").last.click()
                        active = int(page.locator("#studyCase").input_value())
                        assert payload["studies"][active] == peers[-1]
                        if "same_cache_start" in peers[-1]:
                            word = "matched" if peers[-1]["same_cache_start"] else "differed"
                            assert (
                                f"Initial compiler caches {word}"
                                in page.locator("#studyQuestion").inner_text()
                            )
                        assert (
                            page.locator("#repeatRows tr[data-selected=true] button").inner_text() == "Seed 3"
                        )
                        measure.select_option("mpjpe_mm")
                assert not any(
                    s in page.locator("#" + area).inner_text() for s in ("undefined", "NaN", "Infinity")
                )
                layout()
    curves = payload.get("curves", [])
    assert page.locator("#history").is_visible() == bool(curves)
    for i, series in enumerate(curves):
        page.locator("#historyCase").select_option(index=i)
        assert f"{series['common_success']:,} shared" in page.locator("#historySummary").inner_text()
        start, stop = series["targets"][0], series["targets"][-1]
        span = f"{start:,}–{stop:,}" + ("" if series["axis"] == "updates" else " s")
        assert span in page.locator("#historyCase option:checked").inner_text()
        if any(r["seed"] == 0 for r in series["runs"]):
            assert "Seed 0 calibration" in page.locator("#historySummary").inner_text()
        if len(series["runs"]) > 1 and all("training" in r for r in series["runs"]):
            for j, trial in enumerate(series["runs"]):
                page.locator("#historyKeys button").nth(j).click()
                page.locator("#traceMetric").select_option("1")
                page.locator("#traceExtreme").click()
                step = min(trial["training"]["samples"], key=lambda a: a[1])[0]
                assert f"{step:,}" in page.locator("#traceValue").inner_text()
        page.locator("#historyKeys button").last.click()
        points = series["runs"][-1]["points"]
        training = series["runs"][-1].get("training")
        assert page.locator("#trainingTrace").is_visible() == bool(training)
        if training:
            samples = training["samples"]
            assert page.locator("#traceGraph").is_visible()
            for k, extreme in [(1, min), (2, max), (3, max), (4, min)]:
                page.locator("#traceMetric").select_option(str(k))
                target = extreme(samples, key=lambda t: t[k])[0]
                probe = page.locator("#traceProbe")
                probe.press("Home")
                assert f"{samples[0][0]:,}" in page.locator("#traceValue").inner_text()
                page.locator("#traceExtreme").click()
                assert f"{target:,}" in page.locator("#traceValue").inner_text()
                assert int(probe.input_value()) == (target - samples[0][0]) // 10
            assert len(page.locator("#traceGraph polyline").get_attribute("points").split()) == len(samples)
        assert page.locator("#historyRows tr").count() == len(points)
        page.locator("#historyProfile").select_option("dr")
        page.locator("#historyMetric").select_option("lost")
        assert page.locator("#historyGraph [data-point]").count() == (len(points) - 1) * len(series["runs"])
        page.locator("#historyRows button").first.click()
        assert page.locator("#historyPick").input_value() == "0"
        assert "First selected" in page.locator("#historyDetail").inner_text()
        page.locator("#historyMetric").select_option("failed")
        graph = page.locator("#historyGraph")
        graph.locator("[data-point]").last.press("Enter")
        assert page.locator("#historyPick").input_value() == str(len(points) - 1)
        assert graph.locator('[aria-pressed="true"]').count() == 1
        failed = points[-1]["profiles"]["dr"]["failed"]
        assert f"{failed:,} / {series['clips']:,}" in page.locator("#historyDetail").inner_text()
        match = points[-1].get("matched_full")
        full = page.locator("#historyFull")
        assert full.is_visible() == bool(match)
        if match:
            assert f"{match['dr']['failed']:,} / {match['count']:,}" in full.inner_text()
        for name in ("mpjpe_mm", "saturation"):
            page.locator("#historyMetric").select_option(name)
            if series["common_success"]:
                assert graph.locator("circle.hit").count() == len(points) * len(series["runs"])
            else:
                assert "No common successes" in graph.text_content()
        if series["recipe"] == "native6h":
            page.locator("#historyAxis").select_option("trainer_s")
            assert "Trainer time" in graph.text_content()
            if training:
                assert page.locator("#traceHint").is_visible()
                assert page.locator("#traceGraph").is_hidden()
        page.locator("#historyAxis").select_option("checkpoint_s")
        page.locator("#historyMetric").select_option("failed")
        windows = page.locator("#historyWindows")
        others = series.get("other_windows", [])
        assert windows.is_visible() == bool(others)
        for j, other in enumerate(others):
            page.locator("#historyMetric").select_option("mpjpe_mm")
            dest = curves[other]
            button = windows.locator("button").nth(j)
            assert f"{dest['common_success']:,} shared" in button.inner_text()
            button.click()
            assert page.locator("#historyCase").input_value() == str(other)
            assert page.locator("#historyMetric").input_value() == "mpjpe_mm"
            assert page.locator("#historyProfile").input_value() == "dr"
            assert page.locator("#historyKeys button").last.get_attribute("aria-pressed") == "true"
            at = dest["targets"].index(stop) if stop in dest["targets"] else 0
            assert page.locator("#historyPick").input_value() == str(at)
            layout()
            windows.locator("button").nth(dest["other_windows"].index(i)).click()
            assert page.locator("#historyCase").input_value() == str(i)
            page.locator("#historyRows button").last.click()
            page.locator("#historyMetric").select_option("failed")
        assert not any(s in page.locator("#history").inner_text() for s in ("NaN", "undefined", "Infinity"))
        layout()
    for i, dataset in enumerate(payload.get("dev", [])):
        page.locator("#devDataset").select_option(index=i)
        recipe = page.locator("#devRecipe")
        for j in range(recipe.locator("option").count()):
            recipe.select_option(index=j)
            selected = page.locator("#devSeed").input_value()
            selected_rows = [
                r
                for r in dataset["runs"]
                if r["recipe"] == recipe.input_value()
                and (1 <= r["seed"] <= 3 if selected == "comparison" else str(r["seed"]) == selected)
            ]
            starts = dataset.get("starts", {}).get(recipe.input_value())
            assert bool(starts) == page.locator("#starts").is_visible()
            if starts:
                page.locator("#starts summary").click()
                for horizon in ("25", "50", "100"):
                    page.locator("#startTime").select_option(horizon)
                    outcomes = [
                        trial["steps"][horizon]
                        for series in starts["methods"].values()
                        for trial in series["trials"]
                    ]
                    expected = [
                        f"{p['low_only'] + p['both']:,} / {p['reference_only'] + p['both']:,}"
                        for p in outcomes
                    ]
                    assert page.locator("#startBars strong").all_text_contents() == expected
                    assert page.locator("#startRows tr").count() == len(outcomes)
                    assert page.locator("#startConsistent").is_visible()
                    followups = starts.get("population", [])
                    assert page.locator("#startPopulation").is_visible() == bool(followups)
                    cards = page.locator("#populationRows article")
                    assert cards.count() == len(followups)
                    for i_card, row in enumerate(followups):
                        m = row["windows"][horizon]
                        card = cards.nth(i_card).inner_text()
                        assert f"{m['low']:,} / {m['eligible']:,}" in card
                        assert f"{m['low_failed']:,} / {m['failed']:,}" in card
                        assert f"disagreed on {m['disagreements']:,} of {starts['pairs'] * 2:,}" in card
                    layout()
                page.locator("#devSeed").select_option("2")
                assert page.locator("#startRows tr").count() == 3
                assert page.locator("#populationRows article").count() == sum(
                    r["seed"] == 2 for r in followups
                )
                assert page.locator("#startConsistent").is_hidden()
                page.locator("#devProfile").select_option("dr")
                assert page.locator("#starts").is_hidden()
                page.locator("#devProfile").select_option("nominal")
                page.locator("#devSeed").select_option(selected)
                page.locator("#starts summary").click()
            linked = [r for r in selected_rows if r.get("matched_full")]
            assert bool(linked) == page.locator("#devCrossCheck").is_visible()
            for condition in ("delay20", "dr", "nominal"):
                page.locator("#devProfile").select_option(condition)
                check_draws(page, selected_rows, condition, layout)
                tables = [
                    r["failure_timing"][condition]
                    for r in selected_rows
                    if condition in r.get("failure_timing", {})
                ]
                assert bool(tables) == page.locator("#exposure").is_visible()
                overlaps = [
                    r["failure_overlap"][condition]
                    for r in selected_rows
                    if condition in r.get("failure_overlap", {})
                    and sum(t["method"] == r["method"] for t in selected_rows) == 3
                ]
                assert bool(overlaps) == page.locator("#overlap").is_visible()
                across = next((r["shared_failures"] for r in selected_rows if "shared_failures" in r), None)
                show_shared = bool(across and condition == "nominal" and selected == "comparison")
                assert show_shared == page.locator("#sharedFailures").is_visible()
                errors_panel = next((r["shared_errors"] for r in selected_rows if "shared_errors" in r), None)
                assert (show_shared and bool(errors_panel)) == page.locator("#sharedErrors").is_visible()
                if show_shared and errors_panel:
                    check_shared_errors(page, selected_rows, errors_panel)
                retained = next((r["retention"] for r in selected_rows if "retention" in r), None)
                assert (show_shared and bool(retained)) == page.locator("#retention").is_visible()
                if show_shared and retained:
                    check_retention(page, selected_rows, retained)
                if show_shared:
                    for subset in ("bones_seed", "100style", "motion_decode"):
                        page.locator("#sharedSource").select_option(subset)
                        for horizon in (5, 1, -1):
                            page.locator("#sharedWindow").select_option(str(horizon))
                            group = across[subset]
                            table = group["windows"][horizon] if horizon >= 0 else group["full"]
                            for level in (1, 3, 2):
                                page.locator("#sharedThreshold").select_option(str(level))
                                bins = table[level - 1]
                                displayed = page.locator("#sharedRows tr").evaluate_all(
                                    "rows => rows.map(r => [Number(r.dataset.mask),"
                                    "r.children[1].textContent,r.children[2].textContent])"
                                )
                                assert sorted(m for m, *_ in displayed) == list(range(8))
                                total = sum(bins[1:])
                                summary = page.locator("#sharedSummary").inner_text()
                                assert f"{total:,} of {sum(bins):,}" in summary
                                for mask, count, rate in displayed:
                                    assert count == f"{bins[mask]:,}"
                                    if mask and total:
                                        assert (
                                            abs(float(rate.removesuffix("%")) - 100 * bins[mask] / total)
                                            <= 0.051
                                        )
                                    else:
                                        assert rate == "—"
                    page.locator("#devSeed").select_option("1")
                    assert not page.locator("#sharedFailures").is_visible()
                    assert not page.locator("#sharedErrors").is_visible()
                    assert not page.locator("#retention").is_visible()
                    page.locator("#devSeed").select_option(selected)
                    assert page.locator("#sharedFailures .grid").evaluate(
                        "el => el.scrollWidth <= el.clientWidth"
                    )
                    layout()
                if tables:
                    horizons = page.locator("#exposureWindow")
                    for index in (*range(6), -1):
                        horizons.select_option(str(index))
                        check_exposure(page, tables, index)
                        if overlaps:
                            repeated = page.locator("#overlapRows tr").evaluate_all(
                                "rows => rows.map(r => Array.from(r.children).slice(2).map(c=>c.textContent))"
                            )
                            counts = [
                                s["windows"][index] if index >= 0 else s["full"]
                                for table in overlaps
                                for s in table.values()
                            ]
                            assert sorted(t[:4] for t in repeated) == sorted(
                                [f"{n:,}" for n in row] for row in counts
                            )
                            for *cells, ratio in repeated:
                                n = [int(s.replace(",", "")) for s in cells]
                                total = sum(n[1:])
                                if total:
                                    assert abs(float(ratio.removesuffix("%")) - 100 * n[3] / total) <= 0.051
                                else:
                                    assert ratio == "—"
                    horizons.select_option("1")
                    layout()
                pairs = [
                    r["relative_to_nominal"][condition]
                    for r in selected_rows
                    if condition in r.get("relative_to_nominal", {})
                ]
                assert bool(pairs) == page.locator("#devPairs").is_visible()
                if pairs:
                    totals = page.locator("#devPairRows tr td:nth-child(2)").all_text_contents()
                    assert sorted(totals) == sorted(f"{pair['lost']:,}" for pair in pairs)
                    layout()
            if linked:
                for profile in ("dr", "delay20", "nominal"):
                    page.locator("#devProfile").select_option(profile)
                    missed = sum(
                        r["profiles"][profile]["failed"] == 0 and r["matched_full"][profile]["failed"] > 0
                        for r in linked
                    )
                    assert page.locator("#devRows .fullFails.warn").count() == missed
                    for field, selector, places in (
                        ("failed", ".fullFails", 0),
                        ("mpjpe_mm", ".fullError", 2),
                    ):
                        expected = [f"{r['matched_full'][profile][field]:,.{places}f}" for r in linked]
                        expected.extend(["—"] * (len(selected_rows) - len(linked)))
                        assert sorted(page.locator("#devRows " + selector).all_text_contents()) == sorted(
                            expected
                        )
                    layout()
            timed = [r for r in selected_rows if r.get("latency_trials")]
            assert bool(timed) == page.locator("#timings").is_visible()
            if timed:
                page.locator("#timings summary").click()
                bars = page.locator("#timingBars .devBar")
                assert bars.count() == len(timed)
                for measure in ("p99_ms", "max_ms", "p50_ms", "p99_9_ms", "p95_ms"):
                    page.locator("#timingMetric").select_option(measure)
                    expected = [
                        " / ".join(f"{t[measure]:,.2f}" for t in r["latency_trials"]) + " ms" for r in timed
                    ]
                    assert sorted(bars.locator("strong").all_text_contents()) == sorted(expected)
                layout()
                page.locator("#timings summary").click()
            runs = [r for r in selected_rows if r.get("coverage")]
            assert bool(runs) == page.locator("#audit").is_visible()
            if not runs:
                continue
            assert page.locator("#auditRows tr").count() == len(runs)
            for key in ("99", "99.9", "99.99", "100"):
                page.locator("#auditLevel").select_option(key)
                assert page.locator("#auditTarget").inner_text().startswith(key + "%")
                assert [r["coverage"][key]["status"] for r in runs].count("certified") == page.locator(
                    "#auditRows td.good"
                ).count()
            page.locator("#auditRun").select_option(index=len(runs) - 1)
            step = page.locator("#auditStep")
            assert int(step.get_attribute("max")) == page.locator("#auditStrip i").count()
            step.evaluate("s => { s.value=1; s.dispatchEvent(new Event('input')); }")
            assert page.locator("#auditCaption").inner_text().startswith("Save 1 of ")
            assert page.locator("#auditStrip i").first.get_attribute("aria-current") == "true"
            page.locator("#auditRows button").first.click()
            assert page.locator("#auditRows tr").first.get_attribute("data-selected") == "true"
            for key in ("99.99", "100"):
                page.locator("#auditLevel").select_option(key)
                future = page.locator("#auditNext")
                mark = runs[0]["coverage"][key]
                assert future.is_visible() == bool(mark["next_save_s"])
                if future.is_visible():
                    step.press("End")
                    future.click()
                    sec = mark["next_save_s"]
                    pos = next(j for j, s in enumerate(runs[0]["nominal_trace"], 1) if s["seconds"] == sec)
                    assert step.input_value() == str(pos)
                    assert "Needs evidence" in page.locator("#auditCaption").inner_text()
            panel = page.locator("#auditCosts")
            assert panel.is_visible() == bool(runs[0].get("subset_costs"))
            if panel.is_visible():
                panel.locator("summary").click()
                for key in ("99.99", "100"):
                    page.locator("#auditLevel").select_option(key)
                    costs = list(runs[0]["subset_costs"].values())
                    assert page.locator("#costRows td:last-child").all_text_contents() == [
                        f"{d['unique_exclusions'][key]:,}" for d in costs
                    ]
                    assert (
                        f"{sum(d['clip_replays'] for d in costs):,} clip replays"
                        in page.locator("#auditWork").inner_text()
                    )
                layout()
                panel.locator("summary").click()
            layout()
    print(f"{width}px, {len(payload['groups'])} groups OK", flush=True)


def main():
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("html", type=Path)
    parser.add_argument("--widths", type=int, nargs="+", default=[320, 390, 745, 1280])
    args = parser.parse_args()
    source = args.html.resolve(strict=True)
    with sync_playwright() as playwright:
        browser = playwright.firefox.launch(headless=True)
        try:
            for width in args.widths:
                page = browser.new_page(
                    offline=True,
                    viewport={"width": width, "height": 940},
                    color_scheme="dark" if width < 400 else "light",
                )
                check(page, source, width)
                page.close()
        finally:
            browser.close()


if __name__ == "__main__":
    main()
