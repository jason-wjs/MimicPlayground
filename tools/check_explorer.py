"""Optional browser checks for a locally generated offline explorer. Requires Playwright and Firefox."""

import argparse
import json
from pathlib import Path


def check(page, source, width):
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.on("request", lambda req: errors.append(req.url) if req.url.startswith("http") else None)
    page.set_default_timeout(4500)
    page.goto(source.as_uri())
    payload = json.loads(page.locator("#mplay-data").text_content())
    rows = page.locator("#body tr[data-key]")

    def layout():
        assert not errors, errors
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), width
        assert not page.locator("main").get_by_text("NaN", exact=True).count()

    def view(name):
        page.locator(f'[data-view="{name}"]').click()
        layout()

    for index, group in enumerate(payload["groups"]):
        page.locator("#group").select_option(index=index)
        policies = group["fixed"]
        assert rows.count() == len(policies)
        page.locator("#limits summary").click()
        budget = page.locator('[data-limit="seconds"]')
        budget.fill("0")
        assert rows.count() == 0 and "No matching" in page.locator("#inspect").inner_text()
        cutoff = min(p["seconds"] for p in policies)
        budget.fill(str(cutoff))
        keep = [p for p in policies if p["seconds"] <= cutoff]
        assert rows.count() == len(keep)
        view("robust")
        assert rows.count() == len(keep)
        cap_dr = page.locator('[data-limit="dr_failed"]')
        cap_dr.fill("0.5")
        assert page.locator("#limitError").is_visible() and rows.count() == 0
        cap_dr.fill("0")
        assert rows.count() == sum(p["dr_failed"] == 0 for p in keep)
        assert page.locator("#limitError").is_hidden()
        cap_dr.fill("")
        budget.fill("-5")
        assert page.locator("#limitError").is_visible() and rows.count() == 0
        budget.fill("")
        for key in ("mpjpe_mm", "p99_ms", "dr_failed", "delay20_failed"):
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
        latency = page.locator('[data-limit="p99_ms"]')
        latency.fill("1000")
        view("pareto")
        assert rows.count() == sum(
            r.get("p99_ms") is not None and r["p99_ms"] <= 1000 for r in group["pareto"]
        )
        view("speed")
        assert page.locator("#limits").is_hidden() and rows.count() == len(policies)
        view("curve")
        assert page.locator("#limits").is_hidden()
        view("trade")
        assert latency.input_value() == "1000"
        page.locator("#reset").click()
        assert latency.input_value() == "" and rows.count() == len(policies)
        assert not page.locator("#limits").evaluate("el => el.open")
        layout()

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
                assert not any(
                    s in page.locator("#" + area).inner_text() for s in ("undefined", "NaN", "Infinity")
                )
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
