"""Check the five-method study against the frozen CPU results and public replay pairs."""

import csv
import io
import json
import math
from statistics import median
from xml.etree import ElementTree

import pytest

from mimicplayground.sim import PROFILES
from tools.build_site import ROOT, build
from tools.replay_study import RANKED, export_cpu, ranking_changes, study
from tools.study_chart import render


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


WARP = ROOT / "benchmarks/mjwarp_g1"
FLASH = ROOT / "benchmarks/flashmimic_g1_v1"


@pytest.mark.parametrize(
    "release, scores",
    [("budget30_g1_v1", "budget30.csv"), ("full323k_official_g1_v1", "full_official.csv")],
)
def test_cpu_controls_are_the_published_policies(release, scores):
    folder = ROOT / "benchmarks" / release / "comparison"
    runs = json.loads((folder / "dataset_manifest.json").read_text())["runs"]
    table = read(WARP / scores)
    reference = {
        (r["method"], r["seed"], r["profile"]): r
        for r in table
        if r["backend"] == "cpu-v1" and r["method"] != "flashmimic-sprint-88"
    }
    for row in read(folder / "fixed_budget.csv"):
        for profile in PROFILES:
            score = reference.pop((row["method"], row["seed"], profile))
            assert score["policy_sha256"] == runs[row["run"]]["policy_sha256"]
            assert float(score["save_s"]) == pytest.approx(float(row["seconds"]), abs=1e-7)
            prefix = "" if profile == "nominal" else profile + "_"
            for field in ("failed", "steps"):
                assert score[field] == row[prefix + field]
    assert not reference


def test_five_tracker_cpu_scores_use_the_same_final_checkpoints():
    frozen = ROOT / "benchmarks/budget30_g1_v1/comparison"
    runs = json.loads((frozen / "dataset_manifest.json").read_text())["runs"]
    checkpoints = {r["policy_sha256"]: r["checkpoint_sha256"] for r in runs.values()}
    checkpoints.update(
        (r["policy_sha256"], r["checkpoint_sha256"])
        for r in read(FLASH / "full.csv")
        if r["mark_s"] == "1800"
    )
    rows = read(FLASH / "cpu_budget30.csv")
    assert len(rows) == 45
    for row in rows:
        assert row["checkpoint_sha256"] == checkpoints[row["policy_sha256"]]
        assert row["common_success"] == "118262"


def test_nominal_pose_leader_and_perfect_final_policies_are_different():
    nominal = [r for r in read(FLASH / "cpu_budget30.csv") if r["profile"] == "nominal"]
    groups = {m: [r for r in nominal if r["method"] == m] for m in {r["method"] for r in nominal}}
    pose = {m: median(float(r["common_mpjpe_mm"]) for r in rows) for m, rows in groups.items()}
    assert min(pose, key=pose.get) == "flashmimic-sprint-88"
    assert round(min(pose.values()), 2) == 10.42
    failures = {m: sorted(int(r["failed"]) for r in rows) for m, rows in groups.items()}
    assert {m for m, counts in failures.items() if not any(counts)} == {"xmimic"}
    assert failures["mimicnow"] == [0, 0, 3]
    assert failures["flashmimic-sprint-88"] == [251, 431, 514]


def test_strict_mode_repeats_match_the_files_but_still_disagree_with_cpu(tmp_path):
    build(tmp_path)
    page = (tmp_path / "study.html").read_text()
    pairs = [r for r in read(WARP / "modes.csv") if r["batch"] == "2048"]
    repeats = {r["policy_sha256"]: r for r in pairs if r["mode_a"] == r["mode_b"] == "strict"}
    first_runs = {r["policy_sha256"]: r for r in pairs if r["mode_a"] != r["mode_b"]}
    assert len(repeats) == 15 and repeats.keys() == first_runs.keys()
    differences = 0
    for policy, repeat in repeats.items():
        assert repeat["profile"] == "nominal" and repeat["same_clip_bytes"] == "true"
        assert repeat["a_summary_sha256"] == first_runs[policy]["b_summary_sha256"]
        for field in ("lost_vs_cpu", "recovered_vs_cpu"):
            value = repeat[f"a_{field}"]
            assert value == repeat[f"b_{field}"] == first_runs[policy][f"b_{field}"]
            differences += int(value)
    assert f"all {len(repeats)} nominal replay files" in page
    assert f"{differences:,} motion–policy pairs" in page
    assert "#does-strict-mode-reproduce-cpu-outcomes" in page


def test_study_has_separate_populations_and_matches_all_three_profiles(tmp_path):
    build(tmp_path)
    page = (tmp_path / "study.html").read_text()
    for other in ("index.html", "explorer.html"):
        assert 'href="study.html"' in (tmp_path / other).read_text()
    assert 'href="study.html" aria-current="page"' in page
    assert "129,514" in page and "117,593" in page and "118,262" in page
    assert "Motion Data by Bones Studio" in page
    assert "Only XMimic finished every motion in all three final nominal CPU replays." in page
    assert page.count("0, 0 and 3 failures") == 1 and "completed all motions at 750.51 s" in page
    scores = read(WARP / "budget30.csv")
    cpu = read(FLASH / "cpu_budget30.csv")
    for profile in PROFILES:
        panel = page.split(f'id="results-{profile}"', 1)[1].split("</section>", 1)[0]
        for method in {r["method"] for r in scores}:
            group = [r for r in scores if (r["method"], r["profile"]) == (method, profile)]
            row = panel.split(f'data-method="{method}"', 1)[1].split("</tr>", 1)[0]
            reference = [r for r in cpu if (r["method"], r["profile"]) == (method, profile)]
            for field in ["common_mpjpe_mm", "common_root_xy_cm"]:
                assert f">{median(float(r[field]) for r in reference):.2f}<" in row
            for backend in ["cpu-v1", "mjwarp-ordered"]:
                seeds = [r for r in group if r["backend"] == backend]
                assert len(seeds) == 3
                assert f">{median(int(r['failed']) for r in seeds):,}<" in row
                for field in ["common_mpjpe_mm", "common_root_xy_cm"]:
                    assert f">{median(float(r[field]) for r in seeds):.2f}<" in row
        changed = {"nominal": "1,506", "delay20": "3,539", "dr": "2,609"}
        assert f"{changed[profile]} of 1,942,710" in panel and "11 of 11" in panel
    # At seed 2, Sprint-88 has 13 fewer failures on GPU but 59 outcomes change.
    assert "431 / 418<span>59 changed</span>" in page and "1,017.68" in page


@pytest.mark.parametrize(
    "change",
    [
        "duplicate",
        "missing",
        "mixed",
        "different_policy",
        "wrong_curve",
        "wrong_pass",
        "unaligned",
        "nonfinite",
        "wrong_seed",
        "wrong_cpu",
        "partial_pass",
        "different_contact",
        "bad_rank_field",
    ],
)
def test_study_rejects_misaligned_data(change):
    scores = read(WARP / "budget30.csv")
    curves = read(WARP / "curve.csv")
    replays = read(FLASH / "full.csv")
    cpu = read(FLASH / "cpu_budget30.csv")
    first = read(WARP / "first.csv")
    if change == "partial_pass":
        next(
            row
            for row in first
            if row["method"] == "mimicnow" and row["seed"] == "3" and row["gpu_failed"] == "0"
        )["cpu_full"] = "0"
    elif change == "duplicate":
        scores.append(scores[0])
    elif change == "missing":
        scores.pop()
    elif change == "mixed":
        scores[0]["common_success"] = "118262"
    elif change == "different_policy":
        scores[0]["policy_sha256"] = scores[-1]["policy_sha256"]
    elif change == "wrong_pass":
        next(r for r in replays if r["first_99"] == "1")["cpu_failed"] = "1296"
    elif change == "unaligned":
        scores[0]["save_s"] = "1799"
    elif change == "nonfinite":
        scores[0]["common_mpjpe_mm"] = "nan"
    elif change == "different_contact":
        scores[0]["common_contact"] = "117194"
    elif change == "bad_rank_field":
        scores[0]["common_p95_mpjpe_mm"] = "nan"
    elif change == "wrong_cpu":
        cpu[1]["failed"] = "10333"
    elif change == "wrong_seed":
        scores[0]["seed"] = "0"
    else:
        next(r for r in curves if r["budget_s"] == "1800")["failed"] = "4"
    with pytest.raises(ValueError):
        study(scores, read(WARP / "parity.csv"), curves, replays, cpu, first)


@pytest.mark.parametrize("mobile", [True, False])
def test_readme_delay_chart_matches_each_cpu_median_and_scale(mobile):
    path = FLASH / ("delay-mobile.svg" if mobile else "delay.svg")
    document = render(ROOT / "benchmarks", mobile=mobile)
    assert path.read_text() == document
    assert str(path.relative_to(ROOT)) in (ROOT / "README.md").read_text()
    figure = ElementTree.fromstring(document)
    assert not figure.findall(".//{*}script") and "href=" not in document
    scores = read(FLASH / "cpu_budget30.csv")
    for panel in figure.findall("./{*}g"):
        field = panel.get("id")
        scale, limit, fmt = (math.log1p, 4000, ",.0f") if field == "failed" else (float, 30, ".2f")
        rows = panel.findall("./{*}g")
        assert len(rows) == 5
        for row in rows:
            for i, profile in enumerate(("nominal", "delay20")):
                group = [
                    r for r in scores if r["method"] == row.get("data-method") and r["profile"] == profile
                ]
                value = median(float(r[field]) for r in group)
                assert row.find(f"./{{*}}text[@data-value='{profile}']").text == format(value, fmt)
                length = float(row.findall("./{*}rect")[i].get("width"))
                assert length == pytest.approx(
                    (141 if mobile else 219) * scale(value) / scale(limit), abs=0.005
                )


def test_cpu_export_keeps_only_public_fields_and_uses_the_report_population():
    # Rebuild the method subset that anyone can verify from this checkout.
    folder = ROOT / "benchmarks/budget30_g1_v1/comparison"
    out = io.StringIO()
    export_cpu(folder.with_suffix(".json"), out)
    scores = list(csv.DictReader(io.StringIO(out.getvalue())))
    paired = json.loads((folder / "conditions.json").read_text())
    five = read(FLASH / "cpu_budget30.csv")
    assert len(scores) == 36 and scores[0].keys() == five[0].keys()
    names = {(row["method"], row["seed"]): row["run"] for row in read(folder / "fixed_budget.csv")}
    for row in scores:
        method, seed, profile = row["method"], row["seed"], row["profile"]
        name = names[method, seed]
        assert name not in out.getvalue() and "run" not in row
        assert int(row["common_success"]) == paired["common"] == 118824
        measured = paired["runs"][name][profile]
        for key in ("mpjpe_mm", "root_xy_cm"):
            assert row["common_" + key] == f"{measured[key]:.8f}"
        (match,) = [r for r in five if (r["method"], r["seed"], r["profile"]) == (method, seed, profile)]
        assert all(match[k] == row[k] for k in row if not k.startswith("common_"))
    with pytest.raises(ValueError, match="Budget30"):
        export_cpu(ROOT / "benchmarks/official_g1_v1/comparison.json", io.StringIO())


@pytest.mark.parametrize(
    "filename, expected",
    [("budget30.csv", []), ("full_official.csv", [("dr", "common_saturation")])],
)
def test_engine_rankings_on_each_library_and_perturbation(filename, expected):
    rows = read(WARP / filename)
    methods = sorted({r["method"] for r in rows})
    table = {(r["method"], r["seed"], r["profile"], r["backend"]): r for r in rows}
    assert len(RANKED) == 11
    assert [(p, k) for p in PROFILES for k in ranking_changes(table, methods, p)] == expected
    if filename == "budget30.csv":
        # A tie that becomes an ordered pair can keep the same stable sort order.
        for seed in ("1", "2", "3"):
            table["mimicnow", seed, "nominal", "mjwarp-ordered"]["failed"] = "1"
        assert ranking_changes(table, methods, "nominal") == ["failed"]


def test_full_budget_claim_checks_both_medians_and_the_counterexample():
    rows = read(WARP / "full.csv")
    assert {r["common"] for r in rows} == {"315917"}
    group = {(r["method"], r["profile"], int(r["seed"]), r["recipe"]): r for r in rows}
    for method in ("xmimic", "mimicnow", "partymimic"):
        for profile in PROFILES:
            old, new = [
                median(int(group[method, profile, s, recipe]["failed"]) for s in (1, 2, 3))
                for recipe in ("official", "budget30")
            ]
            assert old > new
    old, new = [group["partymimic", "nominal", 2, recipe] for recipe in ("official", "budget30")]
    assert int(new["failed"]) - int(old["failed"]) == 184
    assert round(float(old["mpjpe_mm"]) - float(new["mpjpe_mm"]), 2) == 0.24
