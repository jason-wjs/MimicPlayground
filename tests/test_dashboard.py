import json
import re

import pytest

from mimicplayground.catalog import BONES
from mimicplayground.evaluate import save


def test_research_comparisons_go_through_the_validator_and_cannot_change_ranking(tmp_path, monkeypatch):
    from mimicplayground import dashboard, research_view

    report = tmp_path / "official.json"
    save(report, sample())
    study = tmp_path / "intervention.json"
    save(study, {"internal_only": "NEVER_INCLUDE"})
    replica = tmp_path / "repeat.json"
    save(replica, {"private": "NEVER_INCLUDE"})
    checked = [{"kind": "fixed_updates", "seed": 2, "contrast": "joint_reward"}]

    def verify(paths, repeats):
        assert paths == [study]
        assert repeats == [replica]
        return checked

    monkeypatch.setattr(research_view, "series", verify)
    out = tmp_path / "studies.html"
    dashboard.build([report], out, research=[study], research_repeats=[replica])
    html = out.read_text()
    data = json.loads(html.split(dashboard.PLACEHOLDER)[1].split("</script>")[0])
    assert data["groups"] == [dashboard.load_group(report)]
    assert data["studies"] == checked
    assert "NEVER_INCLUDE" not in html


def test_dev_observations_never_join_ranked_groups_or_publish_private_keys(tmp_path):
    from mimicplayground.dashboard import build
    from mimicplayground.diagnostics import MEASURES

    path = tmp_path / "official.json"
    source = tmp_path / "dev.json"
    save(path, sample())
    measure = dict.fromkeys(MEASURES, 0) | {
        "mpjpe_mm": 19.56,
        "steps": 155500,
        "progress": 1,
        "path": "PRIVATE_TEXT",
    }
    row = {
        "method": "nablamimic",
        "seed": 1,
        "recipe": "budget30",
        "checkpoint_s": 1770,
        "saved": 45,
        "nominal_trace": [
            {
                "seconds": 1770 * i / 45,
                "failure_floor": int(i != 45),
                "full_nominal": i == 45,
                "source": "PRIVATE_TEXT",
            }
            for i in range(1, 46)
        ],
        "last_logged_iteration": 2900,
        "first_all_shards_save_s": 1640.0,
        "gpu_samples": {
            "period_s": 15,
            "samples": 116,
            "observed_s": 1744.5,
            "peak_sampled_mib": 72000,
            "power_w": 425,
            "utilization_pct": 94.3,
            "uuid": "PRIVATE_TEXT",
        },
        "file": "PRIVATE_TEXT",
        "profiles": {p: measure for p in ("nominal", "delay20", "dr")},
    }
    d = {
        "diagnostic_only": True,
        "schema": "g1-dev-v1",
        "split": "dev",
        "scope": BONES.scope,
        "protocol": BONES.protocol,
        "clips": 512,
        "runs": [row],
    }
    save(source, d)
    out = tmp_path / "index.html"
    build([path], out, diagnostics=[source])
    doc = out.read_text()
    assert "PRIVATE_TEXT" not in doc
    record = json.loads(re.search(r'<script type="application/json" id="mplay-data">(.*?)</script>', doc)[1])
    assert record["dev"][0]["runs"][0]["profiles"]["nominal"]["mpjpe_mm"] == 19.56
    assert record["dev"][0]["runs"][0]["first_all_shards_save_s"] == 1640
    assert record["dev"][0]["runs"][0]["gpu_samples"]["peak_sampled_mib"] == 72000
    r = record["dev"][0]["runs"][0]
    assert r["coverage"]["100"]["seconds"] == 1770
    assert r["coverage"]["99.9"]["status"] == "unresolved"
    assert r["nominal_trace"][-1] == {"seconds": 1770, "failure_floor": 0, "full_nominal": True}
    assert {r["method"] for r in record["groups"][0]["fixed"]} == {"alpha"}
    with pytest.raises(ValueError):
        build([path], tmp_path / "duplicate", diagnostics=[source, source])
    for change in (
        {"diagnostic_only": False},
        {"runs": [row, row]},
        {"clips": 32},
        {"protocol": "other"},
        {"runs": [row | {"checkpoint_s": 1801}]},
        {"runs": [row | {"method": "</script>"}]},
        {"runs": [row | {"saved": 40}]},
        {"runs": [row | {"checkpoint_s": 1771}]},
        {"runs": [row | {"nominal_trace": list(reversed(row["nominal_trace"]))}]},
        {"runs": [row | {"profiles": row["profiles"] | {"nominal": measure | {"failed": 1}}}]},
        {"runs": [row | {"profiles": {"nominal": measure}}]},
        {"runs": [row | {"gpu_samples": row["gpu_samples"] | {"utilization_pct": 101}}]},
        {"runs": [row | {"gpu_samples": row["gpu_samples"] | {"observed_s": 1771}}]},
        {"runs": [row | {"gpu_samples": row["gpu_samples"] | {"period_s": 0}}]},
        {"runs": [row | {"gpu_samples": row["gpu_samples"] | {"samples": 0}}]},
        {"runs": [row | {"gpu_samples": row["gpu_samples"] | {"power_w": -1}}]},
    ):
        save(source, d | change)
        with pytest.raises(ValueError):
            build([path], tmp_path / "bad.html", diagnostics=[source])
    for change in (
        {"seconds": True},
        {"failure_floor": -1},
        {"failure_floor": 129515},
        {"failure_floor": True},
        {"full_nominal": 1},
        {"seconds": 0},
        {"seconds": 100},
    ):
        trace = row["nominal_trace"]
        save(source, d | {"runs": [row | {"nominal_trace": [trace[0] | change, *trace[1:]]}]})
        with pytest.raises(ValueError):
            build([path], tmp_path / "bad.html", diagnostics=[source])


def sample():
    row = {
        "run": "alpha-official-s0",
        "method": "alpha",
        "seed": 0,
        "recipe": "official",
        "failed": 0,
        "full": True,
        "complete": True,
        "count": BONES.clips,
        "seconds": 70.0,
        "file": "ckpt.npz",
        "mpjpe_mm": 15.2,
        "root_xy_cm": 5.1,
        "delay20_failed": 3,
        "dr_failed": 7,
        "p99_ms": 2.5,
        "joint_deg": 2.0,
        "dr_mpjpe_mm": 17.0,
        "saturation": 0.01,
        "rate": 1.9,
        "secret": "PRIVATE_TEXT",
    }
    point = {"seconds": 25.1, "failed": 1, "mpjpe_mm": 16.7, "clip_id": "PRIVATE_TEXT"}
    speed = {
        "run": row["run"],
        "time_to_coverage_s": None,
        "screen": [point],
        "milestones": {"100": {"seconds": None, "observed_s": 70.0, "status": "unresolved"}},
    }
    return {"scope": BONES.scope, "fixed_budget": [row], "pareto": [row], "speedrun": [speed], "gates": None}


def test_explorer_uses_the_rankers_objectives_for_comparing_frontier_saves():
    from mimicplayground import boards, dashboard

    raw = sample()
    doc = dashboard.render([dashboard.group(raw)])
    data = json.loads(doc.split(dashboard.PLACEHOLDER)[1].split("</script>")[0])
    keys = data["frontier_metrics"]
    assert keys == ["seconds", "mpjpe_mm", "joint_deg", "dr_failed", "dr_mpjpe_mm", "saturation", "rate"]
    point = raw["fixed_budget"][0]
    for name in keys:
        assert boards.dominates(point, point | {name: point[name] + 1e-8})
    for name in ("delay20_failed", "root_xy_cm", "p99_ms"):
        assert not boards.dominates(point, point | {name: point[name] + 1})
    assert 'id="frontierEvidence"' in doc


def test_safe_standalone_explorer_preserves_certification_and_frontier(tmp_path):
    from mimicplayground.dashboard import load_group, render

    raw = sample()
    path = tmp_path / "official.json"
    save(path, raw)
    panel = load_group(path)
    assert panel["clips"] == 129514 and panel["cohort"] == "calibration"
    assert panel["fixed"][0]["seconds"] == 70 and panel["pareto"][0]["failed"] == 0
    assert panel["speed"][0]["milestones"]["100"]["status"] == "unresolved"
    assert panel["speed"][0]["screen"][0]["failed"] == 1
    doc = render([panel])
    assert 'id="mplay-data"' in doc and "PRIVATE_TEXT" not in doc
    assert 'src="http' not in doc and "fetch(" not in doc
    assert "fixed_budget.csv" not in doc
    assert "Pareto" in doc and "Speedrun" in doc and "Robustness" in doc
    root = tmp_path / "export"
    root.mkdir()
    (root / "report.html").write_text(render([panel], release=True))
    assert load_group(root) == panel
    assert "fixed_budget.csv" in (root / "report.html").read_text()


def test_html_payload_cannot_end_a_script():
    from mimicplayground.dashboard import group, render

    payload = "</script><script>alert('test')</script>"
    panel = group(sample())
    panel["fixed"][0]["method"] = payload
    doc = render([panel])
    assert payload not in doc
    data = re.search(r'<script type="application/json" id="mplay-data">(.*?)</script>', doc).group(1)
    assert json.loads(data)["groups"][0]["fixed"][0]["method"] == payload


@pytest.mark.parametrize(
    "case",
    [
        "incomplete",
        "wrong_count",
        "missing_speed",
        "mix_recipes",
        "mix_seeds",
        "bad_scope",
        "missing_certification",
        "bad_frontier",
    ],
)
def test_no_cross_protocol_or_spurious_certification(case):
    from mimicplayground.dashboard import group

    data = sample()
    row = data["fixed_budget"][0]
    if case == "incomplete":
        row["complete"] = False
    if case == "wrong_count":
        row["count"] -= 1
    if case == "missing_speed":
        data["speedrun"] = []
    if case in ("mix_recipes", "mix_seeds"):
        data["fixed_budget"].append(
            row | {"run": "beta", **({"recipe": "budget30"} if case == "mix_recipes" else {"seed": 1})}
        )
        data["speedrun"].append(data["speedrun"][0] | {"run": "beta"})
    if case == "bad_scope":
        data["scope"] = "subset"
    if case == "missing_certification":
        data["speedrun"][0]["time_to_coverage_s"] = 70
    if case == "bad_frontier":
        data["pareto"][0] = row | {"failed": 1}
    with pytest.raises(ValueError):
        group(data)


def test_cli_writes_offline_comparison_and_rejects_duplicate_experiments(tmp_path, monkeypatch, capsys):
    import sys

    from mimicplayground import cli

    path = tmp_path / "official.json"
    save(path, sample())
    out = tmp_path / "page.html"
    command = ["mplay", "dashboard", str(path), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", command)
    cli.main()
    assert json.loads(capsys.readouterr().out)["runs"] == 1
    assert 'id="mplay-data"' in out.read_text()
    monkeypatch.setattr(sys, "argv", [*command[:2], str(path), *command[2:]])
    with pytest.raises(ValueError, match="single report"):
        cli.main()


def test_scaling_view_uses_three_seed_intersection_without_promoting_the_heldout(tmp_path):
    from pathlib import Path

    from mimicplayground.dashboard import build

    public = Path("benchmarks/scaling_g1_v1/summary.json")
    path = tmp_path / "official.json"
    save(path, sample())
    out = tmp_path / "comparison.html"
    build([path], out, scaling=public)
    doc = out.read_text()
    match = re.search(r'<script type="application/json" id="mplay-data">(.*?)</script>', doc)
    data = json.loads(match.group(1))
    assert len(data["groups"]) == 1 and data["groups"][0]["clips"] == 129514
    point = next(
        r
        for r in data["scaling"]
        if r["method"] == "xmimic" and r["profile"] == "nominal" and r["recipe"] == "official"
    )
    assert point["clips"] == 295
    assert point["bones129k"]["failed"] == 2 and point["full323k"]["failed"] == 0
    assert point["full323k"]["mean_mpjpe_mm"] == pytest.approx(10.81, abs=0.01)
    assert point["bones129k"]["seconds"] == pytest.approx(62.5, abs=0.01)
    invalid = json.loads(public.read_text())
    invalid["matched"][0]["seeds"] = [0, 1, 2]
    save(tmp_path / "diagnostics.json", invalid)
    with pytest.raises(ValueError, match="seed"):
        build([path], tmp_path / "bad.html", scaling=tmp_path / "diagnostics.json")
